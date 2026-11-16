import { spawn } from "node:child_process"

// The executable and script are fixed installation metadata. Only stdin is
// model-controlled: no shell, filenames, network requests, or scratch writes.
export function validateDraft(runtime, text, signal) {
  if (typeof text !== "string" || Buffer.byteLength(text, "utf8") > 4 * 1024 * 1024) {
    return Promise.resolve({
      valid: false,
      errors: [{ code: "input_size", message: "Draft must be text of at most 4 MiB.",
        hint: "Pass only the complete summary markdown, not the transcript or tool output." }],
      warnings: [],
    })
  }
  return new Promise((resolve, reject) => {
    const child = spawn(runtime.python, [runtime.validator], {
      stdio: ["pipe", "pipe", "pipe"], shell: false, signal, timeout: 10000,
      env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1" },
    })
    let output = ""
    child.stdout.setEncoding("utf8")
    child.stdout.on("data", (chunk) => {
      output += chunk
      if (output.length > 65536) child.kill()
    })
    // Do not echo draft text or subprocess diagnostics into model context.
    child.stderr.resume()
    child.on("error", () => reject(new Error("Summary checker could not start; check its installation.")))
    child.stdin.on("error", () => {}) // close/error below reports a failed checker
    child.on("close", (code) => {
      if (code !== 0 && code !== 1) {
        reject(new Error("Summary checker failed; check its installation."))
        return
      }
      try {
        const result = JSON.parse(output)
        if (typeof result.valid !== "boolean" || !Array.isArray(result.errors)) throw new Error()
        resolve(result)
      } catch {
        reject(new Error("Summary checker returned invalid diagnostics."))
      }
    })
    child.stdin.end(text, "utf8")
  })
}
