# Sample output

Generated for the Calendly test case by running the full pipeline
(generate -> scan -> review -> sandbox) with the built-in **mock LLM**
(no API key was set), so the code is a deterministic reference, not live model output.
Results: scanner PASS (6/6 rules), reviewer approved, sandbox PASS
(12 users, 50 events, 1 retry after a forced 429, 0 non-GET requests, emails masked).
Set LLM_API_KEY to generate with a real model.
