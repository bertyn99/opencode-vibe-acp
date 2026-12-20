import { defineConfig } from "vitest/config"

export default defineConfig({
  test: {
    // bun ran test files sequentially in a single process; keep that ordering so the
    // timing-sensitive polling loops in the suite behave the same under vitest.
    fileParallelism: false,
  },
})
