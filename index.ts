import { OpenRouter } from "@openrouter/sdk";
import type {
  InputsUnion1,
  OpenAIResponsesRefusalContent,
  OpenResponsesResult,
  OutputFunctionCallItem,
  OutputMessageItem,
  OutputReasoningItem,
  ResponseOutputText,
  ResponsesRequestToolFunction,
} from "@openrouter/sdk/models";

const MODEL = "google/gemini-3-flash-preview";
const task = "whats the weather in Kochi?";

const weatherExecute = async (city: string) => {
  const geo: any = await fetch(
    `https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(city)}&count=1`,
  ).then((r) => r.json());

  const place = geo.results?.[0];
  if (!place) return `No location found for ${city}`;

  const data: any = await fetch(
    `https://api.open-meteo.com/v1/forecast?latitude=${place.latitude}&longitude=${place.longitude}&current=temperature_2m`,
  ).then((r) => r.json());

  return `${data.current.temperature_2m}°C in ${place.name}, ${place.country}`;
};

function convertOutputItemToInput(
  item: OpenResponsesResult["output"][number],
): InputsUnion1 {
  if (isOutputMessageItem(item)) {
    const content = item.content.filter(isKnownMessageContent);
    if (content.length !== item.content.length) {
      throw new Error("Received an unsupported message content type");
    }
    return { ...item, content };
  }

  if (isFunctionCallOrReasoningItem(item)) {
    return item;
  }

  throw new Error(`Received an unexpected output item: ${item.type}`);
}

function isOutputMessageItem(
  item: OpenResponsesResult["output"][number],
): item is OutputMessageItem {
  return item.type === "message";
}

function isKnownMessageContent(
  content: OutputMessageItem["content"][number],
): content is OpenAIResponsesRefusalContent | ResponseOutputText {
  return content.type === "output_text" || content.type === "refusal";
}

function isFunctionCallOrReasoningItem(
  item: OpenResponsesResult["output"][number],
): item is OutputFunctionCallItem | OutputReasoningItem {
  return item.type === "function_call" || item.type === "reasoning";
}

const inputs: InputsUnion1[] = [
  {
    role: "user",
    content: task,
  },
];

const tools: ResponsesRequestToolFunction[] = [
  {
    type: "function",
    name: "get_weather",
    description: "fetch weather of given city",
    parameters: {
      type: "object",
      properties: {
        city: {
          type: "string",
          description: "The city whose weather we want",
        },
      },
      required: ["city"],
    },
  },
];

const client = new OpenRouter({
  apiKey: process.env.OPEN_ROUTER_API_KEY,
});

const response = await client.responses.send({
  responsesRequest: {
    model: MODEL,
    input: inputs,
    stream: false,
    tools,
  },
});

const toolcalls = response.output.filter((x) => x.type === "function_call");

if (toolcalls.length === 0) {
  throw new Error("Weather tool was not called");
}

inputs.push(...response.output.map((x) => convertOutputItemToInput(x)));

for (const toolcall of toolcalls) {
  if (toolcall.name != "get_weather") {
    throw new Error("Tool not found");
  }

  const city = JSON.parse(toolcall.arguments).city;
  const weather = await weatherExecute(city);
  inputs.push({
    type: "function_call_output",
    callId: toolcall.callId,
    output: weather.toString(),
  });
}

const response_2 = await client.responses.send({
  responsesRequest: {
    model: MODEL,
    input: inputs,
    tools,
    stream: false,
  },
});

if (!("output" in response_2)) {
  throw new Error("Expected a non-streaming response");
}

const finalMessage = [...response_2.output]
  .reverse()
  .find((item) => item.type === "message");
console.log(
  finalMessage?.content.find((part) => part.type === "output_text")?.text,
);
