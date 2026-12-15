! Shared defaults for the polyfc check_* tests. A test that needs a different
! default defines the macro before including this file.

#ifndef CHECK_TYPE
#define CHECK_TYPE integer
#endif

#ifndef CHECK_KIND
#define CHECK_KIND 4
#endif

#ifndef CHECK_SIZE
#define CHECK_SIZE 100
#endif

#ifndef CHECK_ALLOC
#define CHECK_ALLOC 1
#endif

#ifndef CHECK_ALLOC_ARR
#define CHECK_ALLOC_ARR 1
#endif

#ifndef CHECK_ALLOC_DERIVED
#define CHECK_ALLOC_DERIVED 1
#endif

#ifndef CHECK_ALLOC_MEMBER
#define CHECK_ALLOC_MEMBER 1
#endif

#ifndef CHECK_NUM_KIND
#define CHECK_NUM_KIND 8
#endif

#ifndef CHECK_PPWI
#define CHECK_PPWI 1
#endif
