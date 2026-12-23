import logging

from skryb.recording.audio_segment import AudioSegment

_logger = logging.getLogger(__name__)

# Raise quiet speech until its loudest sample reaches half of full scale.
# Scaling by the true peak is what makes clipping impossible: no sample
# can land above the target.
_TARGET_PEAK = 0.5
# 20 dB. Past this the room noise comes up faster than the voice helps.
_MAX_GAIN = 10.0
# A recording whose loudest moment is this quiet holds no speech worth
# lifting, only the noise floor.
_SILENCE_PEAK = 0.01
_SMALLEST_USEFUL_GAIN = 1.05
_MIN_SPEECH_DURATION_SECONDS = 0.25
# A muted microphone still delivers samples a step either side of zero, and the engine invents a sentence for them.
_MUTED_PEAK = 0.001
# Three steps of a 16-bit sample: surely nothing. Between the two it only looks muted, so a long one gets a chance.
_NO_SOUND_PEAK = 1e-4
# Speech rises and falls, room noise is flat: over 3,720 dictations every short quiet clip with words in it had its
# loud 20 ms stretches at least 7 dB above its quiet ones, and every clip the engine made up "Yeah." for had less.
_FLATTEST_SPEECH_RATIO = 2.24
_FRAME_SAMPLES = 320
_SHORT_SILENCE_MAX_SECONDS = 2.0


def is_silent_or_accidental_tap(audio: AudioSegment) -> bool:
    """Whether *audio* is a brief tap, a muted microphone, or a short clip with nothing but room noise.

    Clips of 2 s or longer with low amplitude are left alone because real
    quiet speech still transcribes once boosted or decoded.
    """
    if audio.duration_seconds < _MIN_SPEECH_DURATION_SECONDS:
        return True
    import numpy as np

    peak = float(np.max(np.abs(audio.data))) if audio.data.size else 0.0
    if peak < _MUTED_PEAK:
        return True
    return audio.duration_seconds < _SHORT_SILENCE_MAX_SECONDS and peak < _SILENCE_PEAK and _is_flat(audio.data)


def _is_flat(samples: "np.ndarray") -> bool:
    import numpy as np

    frames = samples[:samples.size // _FRAME_SAMPLES * _FRAME_SAMPLES].reshape(-1, _FRAME_SAMPLES)
    quiet, loud = np.percentile(frames.std(axis=1), [10, 90])
    return bool(loud < _FLATTEST_SPEECH_RATIO * quiet)


def has_no_sound(audio: AudioSegment) -> bool:
    """Whether the microphone surely sent nothing, so *audio* isn't worth trying or keeping however long it is."""
    return float(abs(audio.data).max()) < _NO_SOUND_PEAK


def boost_quiet_speech(audio: AudioSegment) -> AudioSegment:
    """Bring speech recorded far from the microphone up to a normal level."""
    import numpy as np

    peak = float(np.max(np.abs(audio.data)))
    if peak < _SILENCE_PEAK:
        return audio
    gain = min(_TARGET_PEAK / peak, _MAX_GAIN)
    if gain < _SMALLEST_USEFUL_GAIN:
        return audio
    _logger.info("Boosting quiet speech x%.1f (peak %.3f).", gain, peak)
    return AudioSegment(
        data=(audio.data * np.float32(gain)).astype(np.float32),
        sample_rate=audio.sample_rate,
    )
