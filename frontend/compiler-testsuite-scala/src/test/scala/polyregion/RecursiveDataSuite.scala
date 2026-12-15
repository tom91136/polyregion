package polyregion

class RecursiveDataSuite extends BaseSuite {

  sealed trait Tree
  case class Leaf(v: Int)           extends Tree
  case class Node(l: Tree, r: Tree) extends Tree

  sealed trait Chain
  case object Nil0                     extends Chain
  case class Link(v: Int, next: Chain) extends Chain

  testDeferred("tree-leaf") {
    val t: Tree = Leaf(42)
    t match {
      case Leaf(v)    => v
      case Node(_, _) => 0
    }
  }

  testDeferred("tree-sum") {
    def sum(t: Tree): Int = t match {
      case Leaf(v)    => v
      case Node(l, r) => sum(l) + sum(r)
    }
    sum(Node(Leaf(1), Node(Leaf(2), Leaf(3))))
  }

  testDeferred("chain-length") {
    def len(c: Chain): Int = c match {
      case Nil0          => 0
      case Link(_, next) => 1 + len(next)
    }
    len(Link(1, Link(2, Link(3, Nil0))))
  }

  testDeferred("chain-sum") {
    def total(c: Chain): Int = c match {
      case Nil0          => 0
      case Link(v, next) => v + total(next)
    }
    total(Link(1, Link(2, Nil0)))
  }

  testDeferred("chain-built-in-loop") {
    var c: Chain = Nil0
    for (i <- 0 until 4) c = Link(i, c)
    def total(x: Chain): Int = x match {
      case Nil0          => 0
      case Link(v, next) => v + total(next)
    }
    total(c)
  }

  {
    val c: Chain = Link(1, Link(2, Link(3, Nil0)))
    testDeferred("captured-chain-sum") {
      def total(x: Chain): Int = x match {
        case Nil0          => 0
        case Link(v, next) => v + total(next)
      }
      total(c)
    }
  }

  {
    val t: Tree = Node(Leaf(1), Node(Leaf(2), Leaf(3)))
    testDeferred("captured-tree-sum") {
      def sum(x: Tree): Int = x match {
        case Leaf(v)    => v
        case Node(l, r) => sum(l) + sum(r)
      }
      sum(t)
    }
  }

  {
    val c: Chain = Nil0
    testDeferred("captured-chain-empty") {
      def len(x: Chain): Int = x match {
        case Nil0          => 0
        case Link(_, next) => 1 + len(next)
      }
      len(c)
    }
  }

  testDeferred("nested-option") {
    val o: Option[Option[Int]] = Some(Some(3))
    o match {
      case Some(Some(v)) => v
      case _             => 0
    }
  }

}
