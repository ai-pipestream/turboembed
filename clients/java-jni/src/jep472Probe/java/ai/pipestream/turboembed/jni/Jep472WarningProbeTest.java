package ai.pipestream.turboembed.jni;

import static org.junit.jupiter.api.Assertions.assertNotNull;

import org.junit.jupiter.api.Test;

/**
 * Loads a missing library so Java 24+ prints the JEP 472 warning on the
 * original stderr. {@code :turboembed-jni:jep472Detector} reads that stream.
 * Unrelated warning lines are printed on {@code System.err} and must not
 * trip the same check.
 */
final class Jep472WarningProbeTest {
    @Test
    void loadingAMissingLibrarySurfacesTheJep472WarningOnJava24() {
        System.err.println("WARNING: A terminally deprecated method in java.lang.System has been called");
        System.err.println(
                "WARNING: sun.misc.Unsafe::objectFieldOffset has been called by example.Lib in an unnamed module");
        try {
            System.load("/no/such/libturbo-jep472.so");
        } catch (UnsatisfiedLinkError expected) {
            assertNotNull(expected.getMessage());
        }
    }
}
