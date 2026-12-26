// Minimal features.h shim so CUDA host_config.h's __GNUC__ branch works under mingw.
#ifndef _IGS_FEATURES_SHIM_H
#define _IGS_FEATURES_SHIM_H
#define __THROW
#define __THROWNL
#define __NTH
#define __NTHNL
#define __warndecl
#define __warnattr
#endif
