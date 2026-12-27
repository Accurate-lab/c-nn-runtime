#include "nn/nn_registry.h"
#include "dll_loader.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NN_MAX_OPS 32
#define NN_NAME_CAP 48
#define NN_PATH_CAP 260
#define NN_SYMBOL_CAP 64

typedef struct nn_op_spec {
    char name[NN_NAME_CAP];
    char dll[NN_PATH_CAP];
    char init[NN_SYMBOL_CAP];
    char forward[NN_SYMBOL_CAP];
    char backward[NN_SYMBOL_CAP];
    char get_params[NN_SYMBOL_CAP];
    char release[NN_SYMBOL_CAP];
    int abi_version;
} nn_op_spec_t;

typedef struct nn_specs {
    nn_op_spec_t ops[NN_MAX_OPS];
    int count;
    int version;
} nn_specs_t;

struct nn_runtime {
    int count;
    nn_op_vtable_t table[NN_MAX_OPS];
    char names[NN_MAX_OPS][NN_NAME_CAP];
    void* libraries[NN_MAX_OPS];
};

typedef struct parser {
    const char* text;
    size_t length;
    size_t pos;
} parser_t;

static void skip_ws(parser_t* p) {
    while (p->pos < p->length) {
        unsigned char c = (unsigned char)p->text[p->pos];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') p->pos++;
        else break;
    }
}

static int expect_char(parser_t* p, char c) {
    skip_ws(p);
    if (p->pos >= p->length || p->text[p->pos] != c) return NN_ERR_PARSE;
    p->pos++;
    return NN_OK;
}

static int parse_string(parser_t* p, char* out, size_t capacity) {
    size_t used = 0;
    int rc = expect_char(p, '"');
    if (rc != NN_OK) return rc;
    while (p->pos < p->length) {
        unsigned char c = (unsigned char)p->text[p->pos++];
        if (c == '"') {
            if (!out || capacity == 0) return NN_ERR_PARSE;
            out[used] = '\0';
            return NN_OK;
        }
        if (c < 0x20) return NN_ERR_PARSE;
        if (c == '\\') {
            char esc;
            if (p->pos >= p->length) return NN_ERR_PARSE;
            esc = p->text[p->pos++];
            if (esc == '"' || esc == '\\' || esc == '/') c = (unsigned char)esc;
            else if (esc == 'n') c = '\n';
            else if (esc == 'r') c = '\r';
            else if (esc == 't') c = '\t';
            else return NN_ERR_UNSUPPORTED;
        }
        if (!out || used + 1 >= capacity) return NN_ERR_CAPACITY;
        out[used++] = (char)c;
    }
    return NN_ERR_PARSE;
}

static int parse_int(parser_t* p, int* value) {
    int sign = 1;
    long result = 0;
    size_t digits = 0;
    skip_ws(p);
    if (p->pos < p->length && p->text[p->pos] == '-') { sign = -1; p->pos++; }
    while (p->pos < p->length && isdigit((unsigned char)p->text[p->pos])) {
        if (result > 100000000L) return NN_ERR_PARSE;
        result = result * 10 + (p->text[p->pos++] - '0');
        digits++;
    }
    if (!digits) return NN_ERR_PARSE;
    if (result > 2147483647L) return NN_ERR_PARSE;
    *value = (int)(sign * result);
    return NN_OK;
}

static int skip_value(parser_t* p);

static int skip_container(parser_t* p, char open, char close) {
    int rc = expect_char(p, open);
    if (rc != NN_OK) return rc;
    skip_ws(p);
    if (p->pos < p->length && p->text[p->pos] == close) { p->pos++; return NN_OK; }
    for (;;) {
        if (open == '{') {
            char tmp[8];
            rc = parse_string(p, tmp, sizeof(tmp));
            if (rc != NN_OK) return rc;
            rc = expect_char(p, ':');
            if (rc != NN_OK) return rc;
        }
        rc = skip_value(p);
        if (rc != NN_OK) return rc;
        skip_ws(p);
        if (p->pos < p->length && p->text[p->pos] == ',') { p->pos++; continue; }
        return expect_char(p, close);
    }
}

static int skip_value(parser_t* p) {
    skip_ws(p);
    if (p->pos >= p->length) return NN_ERR_PARSE;
    if (p->text[p->pos] == '"') return parse_string(p, NULL, 0) == NN_ERR_PARSE ? NN_ERR_PARSE : NN_OK;
    if (p->text[p->pos] == '{') return skip_container(p, '{', '}');
    if (p->text[p->pos] == '[') return skip_container(p, '[', ']');
    {
        size_t start = p->pos;
        while (p->pos < p->length) {
            char c = p->text[p->pos];
            if (c == ',' || c == '}' || c == ']' || isspace((unsigned char)c)) break;
            p->pos++;
        }
        return p->pos > start ? NN_OK : NN_ERR_PARSE;
    }
}

static int parse_operator(parser_t* p, nn_op_spec_t* spec) {
    int rc;
    memset(spec, 0, sizeof(*spec));
    rc = expect_char(p, '{');
    if (rc != NN_OK) return rc;
    skip_ws(p);
    if (p->pos < p->length && p->text[p->pos] == '}') return NN_ERR_PARSE;
    for (;;) {
        char key[32];
        rc = parse_string(p, key, sizeof(key));
        if (rc != NN_OK) return rc;
        rc = expect_char(p, ':');
        if (rc != NN_OK) return rc;
        if (strcmp(key, "name") == 0) rc = parse_string(p, spec->name, sizeof(spec->name));
        else if (strcmp(key, "dll") == 0) rc = parse_string(p, spec->dll, sizeof(spec->dll));
        else if (strcmp(key, "init") == 0) rc = parse_string(p, spec->init, sizeof(spec->init));
        else if (strcmp(key, "forward") == 0) rc = parse_string(p, spec->forward, sizeof(spec->forward));
        else if (strcmp(key, "backward") == 0) rc = parse_string(p, spec->backward, sizeof(spec->backward));
        else if (strcmp(key, "get_params") == 0) rc = parse_string(p, spec->get_params, sizeof(spec->get_params));
        else if (strcmp(key, "release") == 0) rc = parse_string(p, spec->release, sizeof(spec->release));
        else if (strcmp(key, "abi_version") == 0) rc = parse_int(p, &spec->abi_version);
        else rc = skip_value(p);
        if (rc != NN_OK) return rc;
        skip_ws(p);
        if (p->pos < p->length && p->text[p->pos] == ',') { p->pos++; continue; }
        rc = expect_char(p, '}');
        break;
    }
    if (rc != NN_OK) return rc;
    if (!spec->name[0] || !spec->dll[0] || !spec->init[0] || !spec->forward[0] ||
        !spec->backward[0] || !spec->get_params[0] || !spec->release[0] || spec->abi_version <= 0) {
        return NN_ERR_PARSE;
    }
    return NN_OK;
}

static int parse_operators(parser_t* p, nn_specs_t* specs) {
    int rc = expect_char(p, '[');
    if (rc != NN_OK) return rc;
    skip_ws(p);
    if (p->pos < p->length && p->text[p->pos] == ']') return NN_ERR_PARSE;
    for (;;) {
        if (specs->count >= NN_MAX_OPS) return NN_ERR_CAPACITY;
        rc = parse_operator(p, &specs->ops[specs->count++]);
        if (rc != NN_OK) return rc;
        skip_ws(p);
        if (p->pos < p->length && p->text[p->pos] == ',') { p->pos++; continue; }
        return expect_char(p, ']');
    }
}

static int parse_document(const char* text, size_t length, nn_specs_t* specs) {
    parser_t p = {text, length, 0};
    int rc;
    memset(specs, 0, sizeof(*specs));
    if (length >= 3 && (unsigned char)text[0] == 0xEF &&
        (unsigned char)text[1] == 0xBB && (unsigned char)text[2] == 0xBF) p.pos = 3;
    rc = expect_char(&p, '{');
    if (rc != NN_OK) return rc;
    for (;;) {
        char key[32];
        skip_ws(&p);
        if (p.pos < p.length && p.text[p.pos] == '}') { p.pos++; break; }
        rc = parse_string(&p, key, sizeof(key));
        if (rc != NN_OK) return rc;
        rc = expect_char(&p, ':');
        if (rc != NN_OK) return rc;
        if (strcmp(key, "version") == 0) rc = parse_int(&p, &specs->version);
        else if (strcmp(key, "operators") == 0) rc = parse_operators(&p, specs);
        else rc = skip_value(&p);
        if (rc != NN_OK) return rc;
        skip_ws(&p);
        if (p.pos < p.length && p.text[p.pos] == ',') { p.pos++; continue; }
        rc = expect_char(&p, '}');
        if (rc != NN_OK) return rc;
        break;
    }
    skip_ws(&p);
    if (p.pos != p.length || specs->version != 1 || specs->count == 0) return NN_ERR_PARSE;
    return NN_OK;
}

static int compare_spec(const void* a, const void* b) {
    const nn_op_spec_t* left = (const nn_op_spec_t*)a;
    const nn_op_spec_t* right = (const nn_op_spec_t*)b;
    return strcmp(left->name, right->name);
}

static int is_absolute_path(const char* path) {
    if (path[0] == '/' || path[0] == '\\') return 1;
    return isalpha((unsigned char)path[0]) && path[1] == ':' &&
           (path[2] == '/' || path[2] == '\\');
}

static int resolve_dll_path(const char* registry_path, const char* dll,
                            char* out, size_t capacity) {
    const char* slash1 = strrchr(registry_path, '/');
    const char* slash2 = strrchr(registry_path, '\\');
    const char* slash = (slash1 > slash2) ? slash1 : slash2;
    size_t dir_len;
    if (is_absolute_path(dll)) {
        if (strlen(dll) + 1 > capacity) return NN_ERR_CAPACITY;
        strcpy(out, dll);
        return NN_OK;
    }
    dir_len = slash ? (size_t)(slash - registry_path + 1) : 0;
    if (dir_len + strlen(dll) + 1 > capacity) return NN_ERR_CAPACITY;
    memcpy(out, registry_path, dir_len);
    strcpy(out + dir_len, dll);
    return NN_OK;
}

static int load_symbol(void* library, const char* name, void* result, size_t size) {
    void* symbol = nn_dll_symbol(library, name);
    if (!symbol) return NN_ERR_NOT_FOUND;
    if (size != sizeof(symbol)) return NN_ERR_INTERNAL;
    memcpy(result, &symbol, size);
    return NN_OK;
}

#define LOAD_FUNC(field, name)                                                  \
    do {                                                                        \
        void* fn_ = NULL;                                                       \
        if (!nn_dll_symbol(lib, name)) return NN_ERR_NOT_FOUND;                 \
        fn_ = nn_dll_symbol(lib, name);                                         \
        memcpy(&vt->field, &fn_, sizeof(fn_));                                  \
    } while (0)

int NN_CALL nn_runtime_load(nn_runtime_t** out, const char* registry_path) {
    FILE* file;
    long file_size;
    char* text = NULL;
    nn_specs_t specs;
    nn_runtime_t* runtime;
    int rc, i;
    if (!out || !registry_path) return NN_ERR_INVALID_ARGUMENT;
    *out = NULL;
    file = fopen(registry_path, "rb");
    if (!file) return NN_ERR_IO;
    if (fseek(file, 0, SEEK_END) != 0) { fclose(file); return NN_ERR_IO; }
    file_size = ftell(file);
    if (file_size <= 0 || file_size > 1024 * 1024) { fclose(file); return NN_ERR_PARSE; }
    rewind(file);
    text = (char*)malloc((size_t)file_size + 1);
    if (!text) { fclose(file); return NN_ERR_OUT_OF_MEMORY; }
    if (fread(text, 1, (size_t)file_size, file) != (size_t)file_size) {
        fclose(file); free(text); return NN_ERR_IO;
    }
    fclose(file);
    text[file_size] = '\0';
    rc = parse_document(text, (size_t)file_size, &specs);
    free(text);
    if (rc != NN_OK) return rc;
    qsort(specs.ops, (size_t)specs.count, sizeof(specs.ops[0]), compare_spec);
    for (i = 1; i < specs.count; ++i) {
        if (strcmp(specs.ops[i - 1].name, specs.ops[i].name) == 0) return NN_ERR_PARSE;
    }
    runtime = (nn_runtime_t*)calloc(1, sizeof(*runtime));
    if (!runtime) return NN_ERR_OUT_OF_MEMORY;
    for (i = 0; i < specs.count; ++i) {
        char dll_path[NN_PATH_CAP + NN_PATH_CAP];
        nn_op_spec_t* spec = &specs.ops[i];
        nn_op_vtable_t* vt = &runtime->table[i];
        void* lib;
        int (*version_fn)(void) = NULL;
        void* symbol;
        rc = resolve_dll_path(registry_path, spec->dll, dll_path, sizeof(dll_path));
        if (rc != NN_OK) goto fail;
        lib = nn_dll_open(dll_path);
        if (!lib) { rc = NN_ERR_LOAD; goto fail; }
        runtime->libraries[i] = lib;
        runtime->count = i + 1;
        strcpy(runtime->names[i], spec->name);
        symbol = nn_dll_symbol(lib, "op_api_version");
        if (!symbol) { rc = NN_ERR_NOT_FOUND; goto fail; }
        memcpy(&version_fn, &symbol, sizeof(symbol));
        if (spec->abi_version != (int)NN_OP_API_VERSION || version_fn() != (int)NN_OP_API_VERSION) {
            rc = NN_ERR_ABI_VERSION; goto fail;
        }
        LOAD_FUNC(init, spec->init);
        LOAD_FUNC(forward, spec->forward);
        LOAD_FUNC(backward, spec->backward);
        LOAD_FUNC(get_params, spec->get_params);
        LOAD_FUNC(release, spec->release);
        vt->api_version = version_fn;
    }
    *out = runtime;
    return NN_OK;
fail:
    nn_runtime_destroy(runtime);
    return rc;
}

void NN_CALL nn_runtime_destroy(nn_runtime_t* runtime) {
    int i;
    if (!runtime) return;
    for (i = 0; i < runtime->count; ++i) {
        if (runtime->libraries[i]) nn_dll_close(runtime->libraries[i]);
    }
    free(runtime);
}

int NN_CALL nn_runtime_count(const nn_runtime_t* runtime) {
    return runtime ? runtime->count : 0;
}

const char* NN_CALL nn_runtime_name(const nn_runtime_t* runtime, int index) {
    if (!runtime || index < 0 || index >= runtime->count) return NULL;
    return runtime->names[index];
}

int NN_CALL nn_runtime_find(const nn_runtime_t* runtime, const char* name) {
    int i;
    if (!runtime || !name) return NN_ERR_NOT_FOUND;
    for (i = 0; i < runtime->count; ++i) {
        if (strcmp(runtime->names[i], name) == 0) return i;
    }
    return NN_ERR_NOT_FOUND;
}

const nn_op_vtable_t* NN_CALL nn_runtime_table(const nn_runtime_t* runtime, int* count) {
    if (!runtime) return NULL;
    if (count) *count = runtime->count;
    return runtime->table;
}
