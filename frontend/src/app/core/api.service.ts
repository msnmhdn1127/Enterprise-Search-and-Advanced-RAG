import { HttpClient, HttpParams } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable } from 'rxjs';
import { AuthService } from './auth.service';
import {
  ChatEvent,
  ChatMessage,
  ConnectorInfo,
  Conversation,
  DocumentInfo,
  MetadataFilter,
  User,
} from './models';

@Injectable({ providedIn: 'root' })
export class ApiService {
  private http = inject(HttpClient);
  private auth = inject(AuthService);

  conversations(): Observable<Conversation[]> {
    return this.http.get<Conversation[]>('/api/conversations');
  }

  messages(id: string): Observable<ChatMessage[]> {
    return this.http.get<ChatMessage[]>(`/api/conversations/${id}`);
  }

  deleteConversation(id: string): Observable<void> {
    return this.http.delete<void>(`/api/conversations/${id}`);
  }

  documents(source?: string): Observable<DocumentInfo[]> {
    const params = source ? new HttpParams().set('source', source) : undefined;
    return this.http.get<DocumentInfo[]>('/api/documents', { params });
  }

  upload(file: File, acl: string, tags: string): Observable<{ document_id: string; chunks: number; status: string }> {
    const form = new FormData();
    form.append('file', file);
    if (acl.trim()) form.append('acl', acl);
    if (tags.trim()) form.append('tags', tags);
    return this.http.post<{ document_id: string; chunks: number; status: string }>('/api/documents/upload', form);
  }

  deleteDocument(id: string): Observable<void> {
    return this.http.delete<void>(`/api/documents/${id}`);
  }

  users(): Observable<User[]> {
    return this.http.get<User[]>('/api/admin/users');
  }

  updateUser(id: string, patch: Partial<Pick<User, 'role' | 'groups'>>): Observable<User> {
    return this.http.patch<User>(`/api/admin/users/${id}`, patch);
  }

  connectors(): Observable<ConnectorInfo[]> {
    return this.http.get<ConnectorInfo[]>('/api/admin/connectors');
  }

  syncConnector(name: string, full = false): Observable<unknown> {
    return this.http.post(`/api/admin/connectors/${name}/sync`, null, { params: { full } });
  }

  /** POST /api/chat and parse the server-sent event stream. HttpClient buffers responses, so this uses fetch. */
  async *chat(
    question: string,
    conversationId: string | null,
    filters: MetadataFilter | null,
    signal?: AbortSignal,
  ): AsyncGenerator<ChatEvent> {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${this.auth.token()}` },
      body: JSON.stringify({ question, conversation_id: conversationId, filters, stream: true }),
      signal,
    });
    if (res.status === 401) {
      this.auth.logout();
      return;
    }
    if (!res.ok || !res.body) {
      const detail = await res.text();
      yield { type: 'error', message: `request failed (${res.status}): ${detail}` };
      return;
    }
    const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += value;
      let idx: number;
      while ((idx = buffer.indexOf('\n\n')) >= 0) {
        const frame = buffer.slice(0, idx);
        buffer = buffer.slice(idx + 2);
        const data = frame
          .split('\n')
          .filter((l) => l.startsWith('data: '))
          .map((l) => l.slice(6))
          .join('\n');
        if (data) yield JSON.parse(data) as ChatEvent;
      }
    }
  }
}
