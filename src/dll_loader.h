#ifndef NN_DLL_LOADER_H
#define NN_DLL_LOADER_H

void* nn_dll_open(const char* path);
void* nn_dll_symbol(void* library, const char* name);
void nn_dll_close(void* library);

#endif
