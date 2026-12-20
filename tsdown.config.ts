import { defineConfig } from "tsdown";

export default defineConfig({
  entry: ["src/plugin.ts"],
  format: ["esm"],
  dts: false,
  clean: true,
  minify: true,
  fixedExtension: false,
});
