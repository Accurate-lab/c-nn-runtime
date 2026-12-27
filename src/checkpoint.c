#include "nn/nn_checkpoint.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const unsigned char CHECKPOINT_MAGIC[8] = {'N','N','C','H','K','P','T','1'};
#define CHECKPOINT_VERSION 1u
#define CHECKPOINT_MAX_FIELDS 1000000u
#define CHECKPOINT_MAX_NAME 128u

static int write_u32(FILE* f, uint32_t value) {
    unsigned char bytes[4];
    bytes[0] = (unsigned char)(value & 0xffu);
    bytes[1] = (unsigned char)((value >> 8) & 0xffu);
    bytes[2] = (unsigned char)((value >> 16) & 0xffu);
    bytes[3] = (unsigned char)((value >> 24) & 0xffu);
    return fwrite(bytes, 1, 4, f) == 4 ? NN_OK : NN_ERR_IO;
}

static int read_u32(FILE* f, uint32_t* value) {
    unsigned char bytes[4];
    if (fread(bytes, 1, 4, f) != 4) return NN_ERR_IO;
    *value = (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8) |
             ((uint32_t)bytes[2] << 16) | ((uint32_t)bytes[3] << 24);
    return NN_OK;
}

static int write_float(FILE* f, float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return write_u32(f, bits);
}

static int read_float(FILE* f, float* value) {
    uint32_t bits;
    int rc = read_u32(f, &bits);
    if (rc != NN_OK) return rc;
    memcpy(value, &bits, sizeof(bits));
    return NN_OK;
}

static int first_context_node(const nn_graph_t* g, int node) {
    int i;
    void* ctx = nn_graph_node_context(g, node);
    for (i = 0; i < node; ++i) {
        if (nn_graph_node_context(g, i) == ctx) return 0;
    }
    return 1;
}

static int count_parameters(const nn_graph_t* g, uint32_t* total) {
    uint32_t count = 0;
    int i;
    if (!g || !total) return NN_ERR_INVALID_ARGUMENT;
    if (!nn_graph_is_frozen(g)) return NN_ERR_NOT_FROZEN;
    for (i = 0; i < nn_graph_node_count(g); ++i) {
        nn_param_view_t* params = NULL;
        int nparams = 0, j;
        if (!first_context_node(g, i)) continue;
        if (nn_graph_node_get_params(g, i, &params, &nparams) != NN_OK) return NN_ERR_STATE;
        for (j = 0; j < nparams; ++j) {
            if (!params[j].name || !params[j].param.data || params[j].param.size == 0 ||
                params[j].param.size > CHECKPOINT_MAX_FIELDS) return NN_ERR_STATE;
            if (++count > CHECKPOINT_MAX_FIELDS) return NN_ERR_CAPACITY;
        }
    }
    *total = count;
    return NN_OK;
}

static int entry_name(int node, const char* param_name, char* out, size_t capacity) {
    int written = snprintf(out, capacity, "node%d.%s", node, param_name ? param_name : "");
    if (written <= 0 || (size_t)written >= capacity) return NN_ERR_CAPACITY;
    return NN_OK;
}

int NN_CALL nn_checkpoint_save(const nn_graph_t* g, const char* path) {
    FILE* f;
    uint32_t total = 0, written = 0;
    int rc, i;
    if (!g || !path || !path[0]) return NN_ERR_INVALID_ARGUMENT;
    rc = count_parameters(g, &total);
    if (rc != NN_OK) return rc;
    f = fopen(path, "wb");
    if (!f) return NN_ERR_IO;
    if (fwrite(CHECKPOINT_MAGIC, 1, sizeof(CHECKPOINT_MAGIC), f) != sizeof(CHECKPOINT_MAGIC) ||
        write_u32(f, CHECKPOINT_VERSION) != NN_OK || write_u32(f, total) != NN_OK) {
        fclose(f); return NN_ERR_IO;
    }
    for (i = 0; i < nn_graph_node_count(g); ++i) {
        nn_param_view_t* params = NULL;
        int nparams = 0, j;
        if (!first_context_node(g, i)) continue;
        rc = nn_graph_node_get_params(g, i, &params, &nparams);
        if (rc != NN_OK) { fclose(f); return NN_ERR_STATE; }
        for (j = 0; j < nparams; ++j) {
            nn_tensor_t t = params[j].param;
            char name[CHECKPOINT_MAX_NAME];
            size_t k;
            rc = entry_name(i, params[j].name, name, sizeof(name));
            if (rc != NN_OK) { fclose(f); return rc; }
            if (write_u32(f, (uint32_t)strlen(name)) != NN_OK ||
                fwrite(name, 1, strlen(name), f) != strlen(name) ||
                write_u32(f, (uint32_t)t.ndim) != NN_OK) { fclose(f); return NN_ERR_IO; }
            if (t.ndim <= 0 || t.ndim > NN_MAX_DIMS) { fclose(f); return NN_ERR_STATE; }
            for (k = 0; k < (size_t)t.ndim; ++k) {
                if (t.shape[k] <= 0 || (uint64_t)t.shape[k] > 0xffffffffu) { fclose(f); return NN_ERR_STATE; }
                if (write_u32(f, (uint32_t)t.shape[k]) != NN_OK) { fclose(f); return NN_ERR_IO; }
            }
            if (write_u32(f, (uint32_t)t.size) != NN_OK) { fclose(f); return NN_ERR_IO; }
            for (k = 0; k < t.size; ++k) {
                if (write_float(f, t.data[k]) != NN_OK) { fclose(f); return NN_ERR_IO; }
            }
            written++;
        }
    }
    if (written != total) { fclose(f); return NN_ERR_INTERNAL; }
    if (fclose(f) != 0) return NN_ERR_IO;
    return NN_OK;
}

int NN_CALL nn_checkpoint_load(nn_graph_t* g, const char* path) {
    FILE* f;
    unsigned char magic[8];
    uint32_t version = 0, total = 0, expected_count = 0, index = 0;
    int rc, i;
    struct temp_param { float* data; size_t count; }* temps = NULL;
    if (!g || !path || !path[0]) return NN_ERR_INVALID_ARGUMENT;
    rc = count_parameters(g, &expected_count);
    if (rc != NN_OK) return rc;
    f = fopen(path, "rb");
    if (!f) return NN_ERR_IO;
    if (fread(magic, 1, sizeof(magic), f) != sizeof(magic) ||
        memcmp(magic, CHECKPOINT_MAGIC, sizeof(magic)) != 0 ||
        read_u32(f, &version) != NN_OK || read_u32(f, &total) != NN_OK) {
        fclose(f); return NN_ERR_PARSE;
    }
    if (version != CHECKPOINT_VERSION || total != expected_count) { fclose(f); return NN_ERR_PARSE; }
    temps = (struct temp_param*)calloc(total ? total : 1, sizeof(*temps));
    if (!temps) { fclose(f); return NN_ERR_OUT_OF_MEMORY; }
    for (i = 0; i < nn_graph_node_count(g) && rc == NN_OK; ++i) {
        nn_param_view_t* params = NULL;
        int nparams = 0, j;
        if (!first_context_node(g, i)) continue;
        rc = nn_graph_node_get_params(g, i, &params, &nparams);
        if (rc != NN_OK) { rc = NN_ERR_STATE; break; }
        for (j = 0; j < nparams && rc == NN_OK; ++j) {
            nn_tensor_t t = params[j].param;
            uint32_t name_len = 0, ndim = 0, elements = 0;
            char name[CHECKPOINT_MAX_NAME + 1];
            char expected[CHECKPOINT_MAX_NAME];
            uint32_t k;
            if (read_u32(f, &name_len) != NN_OK || name_len == 0 || name_len > CHECKPOINT_MAX_NAME ||
                fread(name, 1, name_len, f) != name_len) { rc = NN_ERR_PARSE; break; }
            name[name_len] = '\0';
            if (entry_name(i, params[j].name, expected, sizeof(expected)) != NN_OK ||
                strcmp(name, expected) != 0) { rc = NN_ERR_SHAPE; break; }
            if (read_u32(f, &ndim) != NN_OK || (int)ndim != t.ndim) { rc = NN_ERR_SHAPE; break; }
            for (k = 0; k < ndim; ++k) {
                uint32_t dim = 0;
                if (read_u32(f, &dim) != NN_OK || (uint64_t)dim != (uint64_t)t.shape[k]) {
                    rc = NN_ERR_SHAPE; break;
                }
            }
            if (rc != NN_OK || read_u32(f, &elements) != NN_OK ||
                (size_t)elements != t.size) { rc = NN_ERR_SHAPE; break; }
            temps[index].data = (float*)malloc(t.size * sizeof(float));
            temps[index].count = t.size;
            if (!temps[index].data) { rc = NN_ERR_OUT_OF_MEMORY; break; }
            for (k = 0; k < elements; ++k) {
                if (read_float(f, &temps[index].data[k]) != NN_OK) { rc = NN_ERR_PARSE; break; }
            }
            index++;
        }
    }
    if (rc == NN_OK && index != total) rc = NN_ERR_PARSE;
    if (rc == NN_OK) {
        int extra = fgetc(f);
        if (extra != EOF) rc = NN_ERR_PARSE;
    }
    fclose(f);
    if (rc == NN_OK) {
        /* Validation succeeded: commit all values together. */
        index = 0;
        for (i = 0; i < nn_graph_node_count(g); ++i) {
            nn_param_view_t* params = NULL;
            int nparams = 0, j;
            if (!first_context_node(g, i)) continue;
            if (nn_graph_node_get_params(g, i, &params, &nparams) != NN_OK) { rc = NN_ERR_STATE; break; }
            for (j = 0; j < nparams; ++j) {
                memcpy(params[j].param.data, temps[index].data, temps[index].count * sizeof(float));
                index++;
            }
        }
    }
    for (i = 0; i < (int)total; ++i) free(temps[i].data);
    free(temps);
    return rc;
}
