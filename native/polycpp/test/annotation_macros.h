#pragma once

#ifndef POLYREGION_EXPORT_AS
  #define POLYREGION_EXPORT_AS(name) [[clang::annotate("polyregion_export:" name)]]
#endif
#ifndef POLYREGION_EXPORT_TEMPLATE
  #define POLYREGION_EXPORT_TEMPLATE(name) [[clang::annotate("polyregion_export_template:" name)]]
#endif
#ifndef POLYREGION_IMPLEMENTS
  #define POLYREGION_IMPLEMENTS(name) [[clang::annotate("polyregion_implements:" name)]]
#endif
#ifndef POLYREGION_REQUIRES
  #define POLYREGION_REQUIRES(name) [[clang::annotate("polyregion_requires:" name)]]
#endif
#ifndef POLYREGION_TYPE_VARIABLE
  #define POLYREGION_TYPE_VARIABLE(name) [[clang::annotate("polyregion_type_variable:" name)]]
#endif
#ifndef POLYREGION_CALLABLE_VARIABLE
  #define POLYREGION_CALLABLE_VARIABLE(name) [[clang::annotate("polyregion_callable_variable:" name)]]
#endif
