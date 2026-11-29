Recorded shapes of provider error bodies, used by
`tests/test_provider_errors_explained.py`. They hold no real key: the
placeholder `AIza-NOT-A-REAL-KEY` stands where a key would echo, and
`Rate the private study vignette 7731 from 1 to 7` stands for an echoed prompt.

- `gemini_bad_request.json`: Gemini's OpenAI-compatible endpoint answering a bad
  request, as observed in the 2026-11-28 pilot (finding 4): a one-element list
  whose `error` has the integer `code` 400 and the `status` `INVALID_ARGUMENT`.
- `gemini_rejected_key.json`: the same endpoint refusing a wrong key, as
  observed in pilot part B1; the `details` entries follow Google's published
  `google.rpc.Status` format (`ErrorInfo` with `reason` `API_KEY_INVALID`
  and `metadata`, and a `LocalizedMessage`).
- `openai_object.json`: OpenAI's published error format, an object whose
  `error` has `message`, `type`, `param` and `code`.
- `cloudflare_1010.html`: the HTML page Cloudflare serves with HTTP 403 for
  error 1010 (a banned browser signature), as observed in the pilot (finding 5).
