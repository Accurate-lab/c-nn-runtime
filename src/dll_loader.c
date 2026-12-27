#include "dll_loader.h"

#if defined(_WIN32)
#  include <windows.h>
void* nn_dll_open(const char* path) {
    return (void*)LoadLibraryA(path);
}
void* nn_dll_symbol(void* library, const char* name) {
    return library ? (void*)GetProcAddress((HMODULE)library, name) : NULL;
}
void nn_dll_close(void* library) {
    /* Keep OpenMP-enabled operator DLLs mapped until process exit. Unloading
       a DLL while its vcomp worker pool exists can crash at shutdown. */
    (void)library;
}
#else
#  include <dlfcn.h>
void* nn_dll_open(const char* path) {
    return dlopen(path, RTLD_NOW | RTLD_LOCAL);
}
void* nn_dll_symbol(void* library, const char* name) {
    return library ? dlsym(library, name) : NULL;
}
void nn_dll_close(void* library) {
    if (library) dlclose(library);
}
#endif
