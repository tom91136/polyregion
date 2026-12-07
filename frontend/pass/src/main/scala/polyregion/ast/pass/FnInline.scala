package polyregion.ast.pass

object FnInline extends FnInliner(selective = false, prefix = "_inline_")
