# Hypothesis testing

For any claimed cause or effect: bugs, quirks, regressions, optimizations.

- Start from the code that produces the observed outcome, and list what can trigger it.
  - For a failure, the place the error is raised; for a speedup, where the time is measured.
- Name a cause only with a code-backed chain: X does Y (file:line), which triggers the outcome (file:line).
  - Without that chain the idea is speculative: label it so, and build nothing on it.
- Match the cause to the outcome's class.
  - Example: wrong data gives a misquote, not a stalled solver.
- Check the user's suggestions as hard as your own, and say so when the mechanism doesn't connect.
- Before any experiment that takes more than a few minutes, state the result each hypothesis predicts, then ask.
- Report what is verified apart from what is inferred, and accept "I don't know yet" as an answer.
- Close each refuted lead in writing (what it rules out); after two, go back to the first bullet.
- Keep a gain only when it exceeds the run-to-run noise and the outputs stay identical, or the difference is explained.
