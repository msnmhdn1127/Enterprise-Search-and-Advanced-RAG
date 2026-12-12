export type Role = 'viewer' | 'editor' | 'admin';

export interface User {
  id: string;
  email: string;
  role: Role;
  groups: string[];
}

export interface Citation {
  n: number;
  chunk_id: string;
  document_id: string;
  title: string;
  source: string;
  uri: string | null;
  section: string | null;
  snippet: string;
  score: number;
}

export interface ChatMessage {
  role: 'user' | 'assistant';
  content: string;
  citations: Citation[];
  sources?: Citation[];
  pending?: boolean;
  cached?: string | null;
  timings?: Record<string, number>;
  usage?: { input_tokens: number; output_tokens: number; cost_usd: number };
  error?: string;
}

export interface Conversation {
  id: string;
  title: string;
  created_at: string;
}

export interface DocumentInfo {
  id: string;
  source: string;
  source_id: string;
  title: string;
  uri: string | null;
  acl: string[];
  chunk_count: number;
  created_at: string;
  updated_at: string;
}

export interface MetadataFilter {
  sources?: string[];
  tags?: string[];
  authors?: string[];
  created_after?: string;
  created_before?: string;
}

export interface ConnectorInfo {
  name: string;
  type: string;
  running: boolean;
  last_run_at: string | null;
  last_status: string | null;
  last_report: Record<string, unknown> | null;
}

export type ChatEvent =
  | { type: 'meta'; conversation_id: string; cached: string | null }
  | { type: 'sources'; rewritten_query: string; sources: Citation[] }
  | { type: 'delta'; text: string }
  | { type: 'error'; message: string }
  | {
      type: 'done';
      conversation_id: string;
      answer: string;
      citations: Citation[];
      cached: string | null;
      usage: { input_tokens: number; output_tokens: number; cost_usd: number };
      timings_ms: Record<string, number>;
    };
