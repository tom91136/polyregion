package polyregion.ast.pass

// XXX keep this header when editing the pass: update it, do not remove it
// inlines every call reachable from entry, see FnInliner for the mechanism
// examples:
//   f(x){ ret x+1 }; entry{ y=f(2) }  ->  entry{ y=2+1 }   // f is dropped, the Program has no functions left
// edge cases:
//   no entry  ->  an error, as there is nothing to inline into
object FnInline extends FnInliner(selective = false, prefix = "_inline_")
