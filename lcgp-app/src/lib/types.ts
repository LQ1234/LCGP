export interface Settings {
  model: string;
  thinking: string;
  temperature: number;
  max_tokens: number;
}

export interface Memory {
  id: string;
  title: string;
  content: string;
  created_at: string;
  updated_at: string;
}

export interface ToolCall {
  id: string;
  name: string;
  input: string;
  output: string;
  images: string[];
}

export interface ChatMessage {
  role: "user" | "assistant" | "system";
  content: string;
  images: string[];
  tool_calls: ToolCall[];
  timestamp: string;
  /** For streaming: text segments interleaved with tool calls.
   *  segments[i] is text before tool_calls[i], segments[tool_calls.length] is trailing text. */
  content_segments?: string[];
}

export interface Conversation {
  id: string;
  title: string;
  created_at: string;
  forked_from: string | null;
  messages: ChatMessage[];
}

export interface ConversationSummary {
  id: string;
  title: string;
  created_at: string;
  forked_from: string | null;
  message_count: number;
}

export interface RoutineParam {
  name: string;
  label: string;
  default: string;
  type: string;
}

export interface CalibrationRoutine {
  id: string;
  name: string;
  description: string;
  params: RoutineParam[];
}

export interface MediaItem {
  id: string;
  type: "image" | "pointcloud";
  path: string;
  title: string;
}
