package ai.pipestream.turboembed.jni;

/**
 * Loads a missing library so Java 24+ prints the JEP 472 warning on the
 * original stderr. {@code :turboembed-jni:jep472Detector} captures that
 * stream and does not forward it to the Gradle console.
 */
final class Jep472Probe {
    private Jep472Probe() {
    }

    public static void main(String[] args) {
        try {
            System.load("/no/such/libturbo-jep472.so");
        } catch (UnsatisfiedLinkError expected) {
            if (expected.getMessage() == null) {
                throw expected;
            }
        }
    }
}
