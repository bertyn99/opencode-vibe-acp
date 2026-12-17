/**
 * Pins for the ACP conformance eval (`bun run acp-audit`, scripts/acp-audit.ts). Each check
 * ID (A1..A33) is pinned to its current conformance status; when a gap is implemented, flip
 * its pin to "supported" in the same change — the eval exits 1 until every pin is supported.
 */
import { describe, expect, test } from "bun:test"
import { CHECKS, loadSources, runChecks, type AcpStatus } from "../scripts/acp-audit"

const sources = loadSources(new URL("../src", import.meta.url).pathname)
const results = runChecks(sources)
const byId = new Map(results.map((r) => [r.check.id, r]))

const PINNED: Record<string, AcpStatus> = {
  A1: "supported",
  A2: "supported",
  A3: "supported",
  A4: "supported",
  A5: "supported",
  A6: "supported",
  A7: "supported",
  A8: "supported",
  A9: "supported",
  A10: "supported",
  A11: "supported",
  A12: "supported",
  A13: "supported",
  A14: "supported",
  A15: "supported",
  A16: "supported",
  A17: "supported",
  A18: "supported",
  A19: "supported",
  A20: "supported",
  A21: "supported",
  A22: "supported",
  A23: "supported",
  A24: "supported",
  A25: "supported",
  A26: "supported",
  A27: "supported",
  A28: "supported",
  A29: "supported",
  A30: "supported",
  A31: "supported",
  A32: "supported",
  A33: "supported",
}

describe("acp-audit eval", () => {
  test("check ids are unique and A-series", () => {
    const ids = CHECKS.map((c) => c.id)
    expect(new Set(ids).size).toBe(ids.length)
    for (const id of ids) expect(id).toMatch(/^A\d+$/)
  })

  test("every check is pinned and every pin exists", () => {
    expect(Object.keys(PINNED).sort()).toEqual(CHECKS.map((c) => c.id).sort())
  })

  test("current conformance matches the pins", () => {
    for (const [id, status] of Object.entries(PINNED)) {
      expect(byId.get(id)?.status, `${id} expected ${status}`).toBe(status)
    }
  })

  test("supported checks cite real file:line evidence", () => {
    for (const r of results.filter((r) => r.status === "supported")) {
      expect(r.evidence.length, `${r.check.id} supported without evidence`).toBeGreaterThan(0)
      for (const hit of r.evidence) {
        expect(sources[hit.file], `${r.check.id} evidence file ${hit.file}`).toBeDefined()
        expect(hit.line).toBeGreaterThan(0)
      }
    }
  })

  test("gap checks have no evidence at all", () => {
    for (const r of results.filter((r) => r.status === "gap")) {
      expect(r.evidence, `${r.check.id} gap but found evidence`).toHaveLength(0)
    }
  })

  test("eval covers the spec areas: capabilities, methods, updates, prompt content", () => {
    const specs = CHECKS.map((c) => c.spec).join(" ")
    for (const area of ["ClientCapabilities", "session/", "PromptContent", "InitializeResponse"]) {
      expect(specs).toContain(area)
    }
  })
})
