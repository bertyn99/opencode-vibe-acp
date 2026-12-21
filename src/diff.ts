/** Unchanged lines kept around a change, as `diff` and `git` do. */
const CONTEXT = 3

/** Past this many compared cells the LCS table costs more memory than the region is worth: report a rewrite. */
const MAX_CELLS = 250_000

const SEPARATOR = "==================================================================="

type Line = { kind: " " | "-" | "+"; text: string }

export interface PatchRegion {
  oldText?: string | null
  newText?: string | null
  oldStart?: number
  newStart?: number
}

export interface FilePatchDetails {
  file: string
  patch: string
  additions: number
  deletions: number
  status: "added" | "deleted" | "modified"
}

/**
 * Unified diff of one file's changed regions, in the `Index:`/`---`/`+++`/`@@` form `git diff` writes, or undefined
 * when every region changed nothing. Vibe reports an edit as the old and new text of each changed region and never as
 * a patch. `oldStart`/`newStart` are each region's first line in the file, so hunk headers carry real line numbers.
 */
export function filePatchDetails(file: string, regions: readonly PatchRegion[]): FilePatchDetails | undefined {
  const bodies = regions.flatMap((region) => {
    // Identical text is not a change; text that differs only in its trailing newline still is.
    if (region.oldText === region.newText) return []
    const before = lines(region.oldText)
    const after = lines(region.newText)
    if (!before && !after) return []
    // A side with no line at all is the `-0,0` / `+0,0` form: it starts before the first line, not at it.
    const body = hunk(
      diff(before ?? [], after ?? []),
      before?.length ? (region.oldStart ?? 1) : 0,
      after?.length ? (region.newStart ?? 1) : 0,
    )
    return body ? [body] : []
  })
  if (bodies.length === 0) return undefined
  let additions = 0
  let deletions = 0
  for (const body of bodies) {
    for (const line of body.lines) {
      if (line.kind === "+") additions++
      else if (line.kind === "-") deletions++
    }
  }
  const status = regions.every((region) => region.oldText === null || region.oldText === undefined)
    ? "added"
    : regions.every((region) => region.newText === null || region.newText === undefined)
      ? "deleted"
      : "modified"
  return { file, patch: `${header(file)}${bodies.map(hunkText).join("")}`, additions, deletions, status }
}

/** Unified diff of one changed region; see `filePatchDetails` for the multi-region form. */
export function filePatch(
  file: string,
  oldText: string | null | undefined,
  newText: string | null | undefined,
  oldStart = 1,
  newStart = 1,
): string | undefined {
  return filePatchDetails(file, [{ oldText, newText, oldStart, newStart }])?.patch
}

/** A trailing newline ends the last line, it does not start an empty one. `undefined` is "the file is not there". */
function lines(text: string | null | undefined) {
  if (text === null || text === undefined) return undefined
  const split = text.split("\n")
  if (split[split.length - 1] === "") split.pop()
  return split
}

function header(file: string) {
  return `Index: ${file}\n${SEPARATOR}\n--- ${file}\n+++ ${file}\n`
}

function hunkText(body: { lines: Line[]; oldLine: number; oldCount: number; newLine: number; newCount: number }) {
  const lines = body.lines.map((line) => `${line.kind}${line.text}\n`).join("")
  return `@@ -${body.oldLine},${body.oldCount} +${body.newLine},${body.newCount} @@\n${lines}`
}

/** One hunk around the changed lines, with up to `CONTEXT` unchanged lines on each side. */
function hunk(ops: Line[], oldBase: number, newBase: number) {
  if (ops.length === 0) return undefined
  const first = ops.findIndex((line) => line.kind !== " ")
  const last = ops.findLastIndex((line) => line.kind !== " ")
  // A region that differs only in its trailing newline has no changed line to centre on: show its head as context,
  // so the file still appears in the transcript instead of vanishing as an edit that changed nothing.
  const start = first === -1 ? 0 : Math.max(0, first - CONTEXT)
  const end = first === -1 ? Math.min(ops.length, CONTEXT) : Math.min(ops.length, last + 1 + CONTEXT)
  const slice = ops.slice(start, end)
  const counted = (lines: readonly Line[], kind: " " | "-" | "+") => lines.filter((line) => line.kind === kind).length
  const moved = (kind: " " | "-" | "+") => counted(ops.slice(0, start), kind)
  // Line numbers are 1-based; a side with no line at all is the `-0,0` / `+0,0` form.
  const oldLine = oldBase === 0 ? 0 : oldBase + moved(" ") + moved("-")
  const newLine = newBase === 0 ? 0 : newBase + moved(" ") + moved("+")
  return {
    lines: slice,
    oldLine,
    oldCount: counted(slice, " ") + counted(slice, "-"),
    newLine,
    newCount: counted(slice, " ") + counted(slice, "+"),
  }
}

/** Line diff: unchanged prefix and suffix are matched directly, the middle decides with an LCS table. */
function diff(before: readonly string[], after: readonly string[]): Line[] {
  let head = 0
  while (head < before.length && head < after.length && before[head] === after[head]) head++
  let tail = 0
  while (
    tail < before.length - head &&
    tail < after.length - head &&
    before[before.length - 1 - tail] === after[after.length - 1 - tail]
  )
    tail++
  const region = (lines: readonly string[], from: number) => lines.slice(from, lines.length - tail)
  return [
    ...before.slice(0, head).map((text): Line => ({ kind: " ", text })),
    ...rewrite(region(before, head), region(after, head)),
    ...before.slice(before.length - tail).map((text): Line => ({ kind: " ", text })),
  ]
}

function rewrite(before: readonly string[], after: readonly string[]): Line[] {
  if (before.length === 0 || after.length === 0 || before.length * after.length > MAX_CELLS)
    return [
      ...before.map((text): Line => ({ kind: "-", text })),
      ...after.map((text): Line => ({ kind: "+", text })),
    ]
  // `table[i][j]` counts the lines still in common from `before[i]` and `after[j]` on; walking it emits the
  // longest common subsequence in place, so unchanged lines stay context instead of becoming a rewrite.
  const width = after.length + 1
  const table = new Uint32Array((before.length + 1) * width)
  for (let i = before.length - 1; i >= 0; i--)
    for (let j = after.length - 1; j >= 0; j--)
      table[i * width + j] =
        before[i] === after[j]
          ? table[(i + 1) * width + j + 1]! + 1
          : Math.max(table[(i + 1) * width + j]!, table[i * width + j + 1]!)
  const ops: Line[] = []
  let i = 0
  let j = 0
  while (i < before.length && j < after.length) {
    if (before[i] === after[j]) {
      ops.push({ kind: " ", text: before[i]! })
      i++
    } else if (table[(i + 1) * width + j]! >= table[i * width + j + 1]!) {
      ops.push({ kind: "-", text: before[i]! })
      i++
    } else {
      ops.push({ kind: "+", text: after[j]! })
      j++
    }
  }
  while (i < before.length) ops.push({ kind: "-", text: before[i++]! })
  while (j < after.length) ops.push({ kind: "+", text: after[j++]! })
  return ops
}
