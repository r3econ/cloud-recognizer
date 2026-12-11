package ch.srf.cloudrecognizer

import org.tensorflow.lite.Interpreter
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Runs the model on one preprocessed input (224×224×3 floats, 0–255) and returns its probabilities. */
internal interface ModelRunner : Closeable {
    val inputCount: Int
    val outputCount: Int
    fun run(input: FloatArray): FloatArray
}

/** LiteRT (TensorFlow Lite), bundled rather than from Play services. Calls are serialized; the interpreter isn't thread-safe. */
internal class LiteRtModelRunner(model: ByteBuffer, threadCount: Int = 2) : ModelRunner {
    private val interpreter = try {
        Interpreter(model, Interpreter.Options().setNumThreads(threadCount))
    } catch (e: Exception) {
        throw CloudRecognizerException("could not load the model", e)
    }
    override val inputCount = interpreter.getInputTensor(0).numElements()
    override val outputCount = interpreter.getOutputTensor(0).numElements()
    private val inputBuffer = ByteBuffer.allocateDirect(inputCount * Float.SIZE_BYTES).order(ByteOrder.nativeOrder())
    private val outputBuffer = ByteBuffer.allocateDirect(outputCount * Float.SIZE_BYTES).order(ByteOrder.nativeOrder())

    @Synchronized
    override fun run(input: FloatArray): FloatArray {
        if (input.size != inputCount) {
            throw CloudRecognizerException("expected $inputCount input values, got ${input.size}")
        }
        inputBuffer.rewind()
        inputBuffer.asFloatBuffer().put(input)
        outputBuffer.rewind()
        try {
            interpreter.run(inputBuffer, outputBuffer)
        } catch (e: Exception) {
            throw CloudRecognizerException("inference failed", e)
        }
        outputBuffer.rewind()
        return FloatArray(outputCount).also { outputBuffer.asFloatBuffer().get(it) }
    }

    @Synchronized
    override fun close() {
        interpreter.close()
    }
}
