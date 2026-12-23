#pragma once
// Native Qwen3-ASR-1.7B engine for one AMD GPU. Not thread-safe: one call at a time per engine.
#ifdef __cplusplus
extern "C" {
#endif

#ifdef QASR_BUILD
#define QASR_API __declspec(dllexport)
#else
#define QASR_API __declspec(dllimport)
#endif

typedef struct QasrEngine QasrEngine;

// Loads a qasr.bin made by convert.py. Returns NULL and fills err on failure.
QASR_API QasrEngine* qasr_load(const char* path, char* err, int err_len);
// 16 kHz mono float samples in [-1, 1]. Writes UTF-8 text; returns its length, or -1 (text holds the error).
QASR_API int qasr_transcribe(QasrEngine* engine, const float* pcm, int samples, char* text, int text_len);
// Like qasr_transcribe with the prompt's token ids around the audio instead of the packed ones: the prefix
// ends with <|audio_start|> (a system turn can carry names to spell), the suffix starts with <|audio_end|>
// (it may force the language). Without a forced language the text after <asr_text> is returned.
QASR_API int qasr_transcribe_prompted(QasrEngine* engine, const float* pcm, int samples, const int* prefix,
                                      int prefix_len, const int* suffix, int suffix_len, char* text, int text_len);
// The same for a recording that is still being made and read again and again. guess holds the *guess_len token ids it
// came out as a moment ago (0 the first time) and gets this call's back, at most guess_cap: a good guess makes the call
// faster and never changes the text. stop is this call's own flag: once it isn't 0 the call ends at its next pass, and
// what comes back is only good as the next guess.
QASR_API int qasr_transcribe_guess(QasrEngine* engine, const float* pcm, int samples, const int* prefix, int prefix_len,
                                   const int* suffix, int suffix_len, int* guess, int* guess_len, int guess_cap,
                                   const int* stop, char* text, int text_len);
// JSON timings of the last load or transcribe call.
QASR_API const char* qasr_stats(QasrEngine* engine);
// The model's odds of "?" over "." for the last transcript's final punctuation, from the two tokens'
// logits where it was chosen; -1 when the transcript does not end in "." or "?".
QASR_API float qasr_question_probability(QasrEngine* engine);
// JSON array of per-mark punctuation probabilities for the last transcript. Each entry carries
// "offset" (UTF-8 byte offset), "mark" ("." or "?"), "p_dot", "p_question", "p_comma", and "is_final".
QASR_API const char* qasr_punctuation_marks(QasrEngine* engine);
QASR_API void qasr_free(QasrEngine* engine);

#ifdef __cplusplus
}
#endif
