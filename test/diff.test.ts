import { describe, expect, test } from "vitest"
import { filePatch } from "../src/diff"

const SEPARATOR = "==================================================================="
const header = (oldRange: string, newRange: string, file = "a.txt") =>
  `Index: ${file}\n${SEPARATOR}\n--- ${file}\n+++ ${file}\n@@ -${oldRange} +${newRange} @@\n`

describe("filePatch", () => {
  test("changed lines keep their neighbours as context, numbered from where the region starts", () => {
    const patch = filePatch("a.txt", "one\ntwo\nthree\n", "one\n2\nthree\n", 10, 10)
    expect(patch).toBe(`${header("10,3", "10,3")} one\n-two\n+2\n three\n`)
  })

  test("a file that did not exist is all additions from line zero", () => {
    expect(filePatch("a.txt", undefined, "one\ntwo\n")).toBe(`${header("0,0", "1,2")}+one\n+two\n`)
  })

  test("emptying a file is all deletions down to line zero", () => {
    expect(filePatch("a.txt", "one\ntwo", "")).toBe(`${header("1,2", "0,0")}-one\n-two\n`)
  })

  test("identical text has no patch at all", () => {
    expect(filePatch("a.txt", "same\n", "same\n")).toBeUndefined()
    expect(filePatch("a.txt", undefined, undefined)).toBeUndefined()
  })

  test("more than three unchanged lines on either side are trimmed off the hunk", () => {
    const before = ["a", "b", "c", "d", "e", "old", "f", "g", "h", "i", "j"].join("\n")
    const after = ["a", "b", "c", "d", "e", "new", "f", "g", "h", "i", "j"].join("\n")
    const lines = filePatch("a.txt", before, after)!.split("\n").slice(5, -1)
    expect(lines).toEqual([" c", " d", " e", "-old", "+new", " f", " g", " h"])
  })

  test("unchanged lines inside the changed region stay context instead of a rewrite", () => {
    const patch = filePatch("a.txt", "keep\nold\nkeep\n", "keep\nnew\nkeep\n")
    expect(patch!.split("\n").slice(5, -1)).toEqual([" keep", "-old", "+new", " keep"])
  })

  test("a region too large for the LCS table degrades to a rewrite", () => {
    const before = Array.from({ length: 600 }, (_, index) => `line ${index}`).join("\n")
    const after = Array.from({ length: 600 }, (_, index) => `changed ${index}`).join("\n")
    const patch = filePatch("a.txt", before, after)!
    const body = patch.split("\n").slice(5, -1)
    expect(body.filter((line) => line.startsWith("+"))).toHaveLength(600)
    expect(body.filter((line) => line.startsWith("-"))).toHaveLength(600)
  })

  test("a trailing newline ends the last line rather than adding an empty one", () => {
    expect(filePatch("a.txt", "a\n", "a")).toBe(`${header("1,1", "1,1")} a\n`)
  })
})
