package polyregion.javalang;

import java.lang.annotation.ElementType;
import java.lang.annotation.Retention;
import java.lang.annotation.RetentionPolicy;
import java.lang.annotation.Target;

// CLASS retention lets the compiler recognise calls to stubs in dependencies
@Retention(RetentionPolicy.CLASS)
@Target(ElementType.METHOD)
public @interface Interface {
  String value();
}
