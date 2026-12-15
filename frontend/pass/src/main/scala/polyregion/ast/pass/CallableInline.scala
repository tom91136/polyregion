package polyregion.ast.pass

// XXX keep this header when editing the pass: update it, do not remove it
// inlines only the callees that take a callable or write a term capture, see FnInliner for the mechanism.
// Specialisation has already bound each callable, so inlining the taker leaves only direct calls
// examples:
//   taker(f: &inc, x){ ret inc(x) }; y=taker(inc, a)  ->  y=inc(a)     // takes a callable
//   bump(cap n){ n=n+1 }; bump(m)                     ->  m=m+1        // writes a capture, so acts on the caller's m
//   plain(x){ ret x+1 }; y=plain(a)                   ->  y=plain(a)   // stays a call, and plain is kept
// edge cases:
//   plain overload of a callable taker  ->  stays a call, the overload is matched by its full signature
//   taker called from a kept function   ->  inlined there too; the taker itself is dropped
//   kept function that now needs it     ->  the pass runs again until no kept function takes a callable
//   recursive taker                     ->  stays a call with its callable bound, RecursionLower lowers it
object CallableInline extends FnInliner(selective = true, prefix = "_callable_")
