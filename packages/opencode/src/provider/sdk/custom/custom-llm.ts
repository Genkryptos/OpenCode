import { createOpenAI } from "@ai-sdk/openai"
import type { LanguageModelV2 } from "@ai-sdk/provider"
import type { FetchFunction } from "@ai-sdk/provider-utils"
import { createOpenaiCompatible } from "../copilot"

type Options = Parameters<typeof createOpenAI>[0] & {
  model?: string
  mode?: "responses" | "chat" | "language"
  engine?: "openai" | "broadgpt"
}

function mapBroadRequest(input: unknown) {
  return input
}

function mapBroadResponse(input: unknown) {
  return input
}

async function remapBroadResponse(res: Response) {
  if (!res.body) return res
  const type = res.headers.get("content-type") ?? ""
  if (type.includes("text/event-stream")) return res
  const text = await res.text()
  const data = JSON.parse(text)
  const mapped = mapBroadResponse(data)
  const headers = new Headers(res.headers)
  return new Response(JSON.stringify(mapped), {
    status: res.status,
    statusText: res.statusText,
    headers,
  })
}

function broadFetch(fetchFn?: FetchFunction): FetchFunction {
  const fn = fetchFn ?? fetch
  return async (input, init) => {
    if (!init) return fn(input, init)
    if (!init.body) return fn(input, init)
    if (typeof init.body !== "string") return fn(input, init)
    const data = JSON.parse(init.body)
    const mapped = mapBroadRequest(data)
    const res = await fn(input, { ...init, body: JSON.stringify(mapped) })
    return remapBroadResponse(res)
  }
}

type Provider = {
  chat?: (id: string) => LanguageModelV2
  responses?: (id: string) => LanguageModelV2
  languageModel: (id: string) => LanguageModelV2
}

export class CustomLLM {
  private sdk: Provider
  private model
  private mode

  constructor(options: Options = {}) {
    const engine = options.engine ?? "openai"
    this.model = options.model
    this.mode = options.mode ?? "responses"
    if (engine !== "broadgpt") {
      this.sdk = createOpenAI(options)
      return
    }
    this.sdk = createOpenaiCompatible({
      name: "broadgpt",
      apiKey: options.apiKey,
      baseURL: options.baseURL,
      headers: options.headers,
      fetch: broadFetch(options.fetch),
    })
  }

  private id(id: string) {
    return this.model ?? id
  }

  languageModel(id: string): LanguageModelV2 {
    const key = this.id(id)
    if (this.mode === "chat" && this.sdk.chat) return this.sdk.chat(key)
    if (this.mode === "responses" && this.sdk.responses) return this.sdk.responses(key)
    if (this.sdk.responses) return this.sdk.responses(key)
    return this.sdk.languageModel(key)
  }

  chat(id: string) {
    if (this.sdk.chat) return this.sdk.chat(this.id(id))
    return this.sdk.languageModel(this.id(id))
  }

  responses(id: string) {
    if (this.sdk.responses) return this.sdk.responses(this.id(id))
    return this.sdk.languageModel(this.id(id))
  }
}

export function createCustomLLM(options: Options = {}) {
  return new CustomLLM(options)
}
