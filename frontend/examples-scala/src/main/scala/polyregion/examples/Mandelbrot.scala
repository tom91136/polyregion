package polyregion.examples

import polyregion.par.*

import java.awt.image.BufferedImage
import javax.swing.ImageIcon
import javax.swing.JFrame
import javax.swing.JLabel
import javax.swing.WindowConstants
import scala.annotation.tailrec

object Mandelbrot {

  @SuppressWarnings(Array("bonsai:unread-field", "bonsai:unused-member"))
  private case class Complex(real: Double, imag: Double) {
    def +(that: Complex): Complex = Complex(real + that.real, imag + that.imag)
    def *(that: Complex): Complex =
      Complex(real * that.real - imag * that.imag, real * that.imag + imag * that.real)
    def abs: Double = math.sqrt(real * real + imag * imag)
  }

  private final val Black   = 0xff000000
  private final val Bailout = 4.0

  private val Palette: Array[Int] = Array(
    0xff421e0f, 0xff19071a, 0xff09012f, 0xff040449, 0xff000764, 0xff0c2c8a, 0xff1852b1, 0xff397dd1, 0xff86b5e5,
    0xffd3ecf8, 0xfff1e9bf, 0xfff8c95f, 0xffffaa00, 0xffcc8000, 0xff995700, 0xff6a3403
  )

  private def mix(from: Int, to: Int, x: Double): Int = {
    def channel(shift: Int): Int = {
      val start = (from >> shift) & 0xff
      val end   = (to >> shift) & 0xff
      ((start - end) * x + end).toInt << shift
    }
    Black | channel(16) | channel(8) | channel(0)
  }

  private def shade(z: Complex, iteration: Int): Int = {
    val x = math.log(math.log(z.abs) / 2 / math.log(2)) / math.log(2)
    mix(Palette(iteration % Palette.length), Palette((iteration + 1) % Palette.length), x)
  }

  @tailrec
  private def escape(c: Complex, z: Complex, iteration: Int, maxIterations: Int): Int =
    if (iteration >= maxIterations) Black
    else if (z.abs > Bailout) shade(z, iteration)
    else escape(c, z * z + c, iteration + 1, maxIterations)

  private def render(
      width: Int,
      height: Int,
      centreX: Double,
      centreY: Double,
      zoom: Double,
      maxIterations: Int
  ): Array[Int] = {
    val left  = centreX - 1 / zoom
    val top   = centreY - 1 / zoom
    val stepX = 2 / zoom / width
    val stepY = 2 / zoom / height
    (0 until width * height).par.map { i =>
      val c = Complex(real = left + (i % width) * stepX, imag = top + (i / width) * stepY)
      escape(c, Complex(real = 0, imag = 0), 0, maxIterations)
    }.toArray
  }

  private def show(image: BufferedImage): Unit = {
    val frame = JFrame("Mandelbrot")
    frame.setDefaultCloseOperation(WindowConstants.EXIT_ON_CLOSE)
    frame.getContentPane.add(JLabel(ImageIcon(image)))
    frame.pack()
    frame.setVisible(true)
  }

  def main(args: Array[String]): Unit = {
    val size              = 1024
    val (elapsed, pixels) = time(render(size, size, centreX = -0.7, centreY = 0, zoom = 1, maxIterations = 500))
    println(s"${elapsed / 1e6} ms")
    val image = BufferedImage(size, size, BufferedImage.TYPE_INT_ARGB)
    image.setRGB(0, 0, size, size, pixels, 0, size)
    show(image)
  }
}
