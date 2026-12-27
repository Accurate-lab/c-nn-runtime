#ifndef NN_EXPORT_H
#define NN_EXPORT_H

#if defined(_WIN32)
#  if defined(NN_OPS_EXPORTS)
#    define NN_API __declspec(dllexport)
#  else
#    define NN_API
#  endif
#  define NN_CALL __cdecl
#else
#  if defined(NN_OPS_EXPORTS)
#    define NN_API __attribute__((visibility("default")))
#  else
#    define NN_API
#  endif
#  define NN_CALL
#endif

#ifdef __cplusplus
#  define NN_EXTERN_C extern "C"
#else
#  define NN_EXTERN_C extern
#endif

#endif
