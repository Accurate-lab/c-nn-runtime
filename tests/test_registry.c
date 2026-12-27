#include "nn/nn_registry.h"
#include "nn/nn_graph.h"
#include "test_util.h"

#include <stdio.h>
#include <string.h>

static int write_file(const char* path, const char* text) {
    FILE* f = fopen(path, "wb");
    if (!f) return -1;
    fputs(text, f);
    fclose(f);
    return 0;
}

static int test_good_registry_sorted_and_loaded(void) {
    nn_runtime_t* rt = NULL;
    const nn_op_vtable_t* table;
    int count = 0, code;
    void* ctx = NULL;
    nn_op_init_desc_t desc;
    TEST_ASSERT(nn_runtime_load(&rt, "registry.json") == NN_OK);
    TEST_ASSERT(rt != NULL);
    TEST_ASSERT(nn_runtime_count(rt) == 6);
    /* Assignment must follow sorted names, not source JSON order. */
    TEST_ASSERT(strcmp(nn_runtime_name(rt, 0), "conv2d") == 0);
    TEST_ASSERT(strcmp(nn_runtime_name(rt, 1), "dropout") == 0);
    TEST_ASSERT(strcmp(nn_runtime_name(rt, 2), "fc") == 0);
    TEST_ASSERT(strcmp(nn_runtime_name(rt, 3), "flatten") == 0);
    TEST_ASSERT(strcmp(nn_runtime_name(rt, 4), "maxpool2d") == 0);
    TEST_ASSERT(strcmp(nn_runtime_name(rt, 5), "relu") == 0);
    TEST_ASSERT(nn_runtime_find(rt, "conv2d") == 0);
    TEST_ASSERT(nn_runtime_find(rt, "dropout") == 1);
    TEST_ASSERT(nn_runtime_find(rt, "fc") == 2);
    TEST_ASSERT(nn_runtime_find(rt, "flatten") == 3);
    TEST_ASSERT(nn_runtime_find(rt, "maxpool2d") == 4);
    TEST_ASSERT(nn_runtime_find(rt, "relu") == 5);
    TEST_ASSERT(nn_runtime_find(rt, "missing") < 0);
    table = nn_runtime_table(rt, &count);
    TEST_ASSERT(table != NULL && count == 6);
    code = nn_runtime_find(rt, "fc");
    TEST_ASSERT(table[code].api_version() == (int)NN_OP_API_VERSION);
    memset(&desc, 0, sizeof(desc));
    desc.op_code = (uint32_t)code;
    desc.seed = 42;
    desc.nattrs = 2;
    desc.attrs[0] = 2;
    desc.attrs[1] = 2;
    TEST_ASSERT(table[code].init(&ctx, &desc) == NN_OK);
    TEST_ASSERT(((nn_op_context_t*)ctx)->op_code == (uint32_t)code);
    {
        nn_param_view_t* params = NULL;
        int nparam = 0;
        TEST_ASSERT(table[code].get_params(ctx, &params, &nparam) == NN_OK);
        TEST_ASSERT(nparam == 2 && params[0].param.size == 4 && params[1].param.size == 2);
        TEST_ASSERT(params[0].grad.data != NULL && params[0].grad.size == 4);
    }
    TEST_ASSERT(table[code].release(ctx) == NN_OK);
    nn_runtime_destroy(rt);
    return 0;
}

static int test_missing_registry(void) {
    nn_runtime_t* rt = NULL;
    TEST_ASSERT(nn_runtime_load(&rt, "definitely_not_here.json") == NN_ERR_IO);
    TEST_ASSERT(rt == NULL);
    return 0;
}

static int test_bad_json(void) {
    nn_runtime_t* rt = NULL;
    TEST_ASSERT(write_file("bad_syntax.json", "{\"version\":1,\"operators\":[") == 0);
    TEST_ASSERT(nn_runtime_load(&rt, "bad_syntax.json") == NN_ERR_PARSE);
    TEST_ASSERT(rt == NULL);
    TEST_ASSERT(write_file("bad_version.json", "{\"version\":2,\"operators\":[]}") == 0);
    TEST_ASSERT(nn_runtime_load(&rt, "bad_version.json") == NN_ERR_PARSE);
    return 0;
}

static int test_bad_abi_version(void) {
    nn_runtime_t* rt = NULL;
    const char* text =
        "{\"version\":1,\"operators\":[{\"name\":\"fc\",\"dll\":\"fc.dll\","
        "\"abi_version\":99,\"init\":\"nn_fc_init\",\"forward\":\"nn_fc_forward\","
        "\"backward\":\"nn_fc_backward\",\"get_params\":\"nn_fc_get_params\","
        "\"release\":\"nn_fc_release\"}]}";
    TEST_ASSERT(write_file("bad_abi.json", text) == 0);
    TEST_ASSERT(nn_runtime_load(&rt, "bad_abi.json") == NN_ERR_ABI_VERSION);
    TEST_ASSERT(rt == NULL);
    return 0;
}

static int test_missing_symbol_and_dll(void) {
    nn_runtime_t* rt = NULL;
    const char* no_symbol =
        "{\"version\":1,\"operators\":[{\"name\":\"fc\",\"dll\":\"fc.dll\","
        "\"abi_version\":1,\"init\":\"nn_fc_init\",\"forward\":\"no_such_forward\","
        "\"backward\":\"nn_fc_backward\",\"get_params\":\"nn_fc_get_params\","
        "\"release\":\"nn_fc_release\"}]}";
    const char* no_dll =
        "{\"version\":1,\"operators\":[{\"name\":\"fc\",\"dll\":\"absent.dll\","
        "\"abi_version\":1,\"init\":\"nn_fc_init\",\"forward\":\"nn_fc_forward\","
        "\"backward\":\"nn_fc_backward\",\"get_params\":\"nn_fc_get_params\","
        "\"release\":\"nn_fc_release\"}]}";
    TEST_ASSERT(write_file("bad_symbol.json", no_symbol) == 0);
    TEST_ASSERT(nn_runtime_load(&rt, "bad_symbol.json") == NN_ERR_NOT_FOUND);
    TEST_ASSERT(write_file("bad_dll.json", no_dll) == 0);
    TEST_ASSERT(nn_runtime_load(&rt, "bad_dll.json") == NN_ERR_LOAD);
    return 0;
}

static int test_missing_field_and_duplicate(void) {
    nn_runtime_t* rt = NULL;
    const char* missing =
        "{\"version\":1,\"operators\":[{\"name\":\"fc\",\"dll\":\"fc.dll\"}]}";
    const char* dup =
        "{\"version\":1,\"operators\":["
        "{\"name\":\"fc\",\"dll\":\"fc.dll\",\"abi_version\":1,\"init\":\"nn_fc_init\","
        "\"forward\":\"nn_fc_forward\",\"backward\":\"nn_fc_backward\","
        "\"get_params\":\"nn_fc_get_params\",\"release\":\"nn_fc_release\"},"
        "{\"name\":\"fc\",\"dll\":\"fc.dll\",\"abi_version\":1,\"init\":\"nn_fc_init\","
        "\"forward\":\"nn_fc_forward\",\"backward\":\"nn_fc_backward\","
        "\"get_params\":\"nn_fc_get_params\",\"release\":\"nn_fc_release\"}]}";
    TEST_ASSERT(write_file("missing_field.json", missing) == 0);
    TEST_ASSERT(nn_runtime_load(&rt, "missing_field.json") == NN_ERR_PARSE);
    TEST_ASSERT(write_file("duplicate.json", dup) == 0);
    TEST_ASSERT(nn_runtime_load(&rt, "duplicate.json") == NN_ERR_PARSE);
    return 0;
}

int main(void) {
    RUN_TEST(test_good_registry_sorted_and_loaded);
    RUN_TEST(test_missing_registry);
    RUN_TEST(test_bad_json);
    RUN_TEST(test_bad_abi_version);
    RUN_TEST(test_missing_symbol_and_dll);
    RUN_TEST(test_missing_field_and_duplicate);
    printf("ALL REGISTRY TESTS PASSED\n");
    return 0;
}
