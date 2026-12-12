import { DatePipe, DecimalPipe } from '@angular/common';
import { Component, ElementRef, OnInit, computed, inject, signal, viewChild } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { firstValueFrom } from 'rxjs';
import { ApiService } from '../../core/api.service';
import { ChatMessage, Citation, Conversation, MetadataFilter } from '../../core/models';
import { AnswerComponent } from './answer';

const SOURCES = ['upload', 'jira', 'confluence', 'slack', 'email', 'sharepoint'];

@Component({
  selector: 'app-chat',
  imports: [FormsModule, AnswerComponent, DatePipe, DecimalPipe],
  templateUrl: './chat.html',
  styleUrl: './chat.scss',
})
export class ChatPage implements OnInit {
  private api = inject(ApiService);
  private scroller = viewChild<ElementRef<HTMLElement>>('scroller');

  readonly sourceOptions = SOURCES;
  readonly conversations = signal<Conversation[]>([]);
  readonly conversationId = signal<string | null>(null);
  readonly messages = signal<ChatMessage[]>([]);
  readonly busy = signal(false);
  readonly selected = signal<{ msg: number; n: number } | null>(null);
  readonly selectedSources = signal<string[]>([]);
  readonly showFilters = signal(false);
  question = '';
  createdAfter = '';
  private abort: AbortController | null = null;

  readonly panelSources = computed<Citation[]>(() => {
    const msgs = this.messages();
    const sel = this.selected();
    const idx = sel ? sel.msg : msgs.map((m) => m.role).lastIndexOf('assistant');
    const m = msgs[idx];
    return m ? (m.sources?.length ? m.sources : m.citations) : [];
  });

  async ngOnInit() {
    await this.refreshConversations();
  }

  async refreshConversations() {
    this.conversations.set(await firstValueFrom(this.api.conversations()));
  }

  newConversation() {
    this.abort?.abort();
    this.conversationId.set(null);
    this.messages.set([]);
    this.selected.set(null);
  }

  async open(c: Conversation) {
    this.abort?.abort();
    this.conversationId.set(c.id);
    this.selected.set(null);
    this.messages.set(await firstValueFrom(this.api.messages(c.id)));
    this.scrollDown();
  }

  async remove(c: Conversation, ev: Event) {
    ev.stopPropagation();
    await firstValueFrom(this.api.deleteConversation(c.id));
    if (this.conversationId() === c.id) this.newConversation();
    await this.refreshConversations();
  }

  toggleSource(s: string) {
    this.selectedSources.update((cur) => (cur.includes(s) ? cur.filter((x) => x !== s) : [...cur, s]));
  }

  filters(): MetadataFilter | null {
    const f: MetadataFilter = {};
    if (this.selectedSources().length) f.sources = this.selectedSources();
    if (this.createdAfter) f.created_after = new Date(this.createdAfter).toISOString();
    return Object.keys(f).length ? f : null;
  }

  showSource(msgIndex: number, n: number) {
    this.selected.set({ msg: msgIndex, n });
    document.getElementById(`source-${n}`)?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }

  citedNumbers(m: ChatMessage): number[] {
    return (m.sources?.length ? m.sources : m.citations).map((c) => c.n);
  }

  async ask() {
    const q = this.question.trim();
    if (!q || this.busy()) return;
    this.question = '';
    this.busy.set(true);
    this.selected.set(null);
    const isNew = !this.conversationId();
    this.messages.update((m) => [
      ...m,
      { role: 'user', content: q, citations: [] },
      { role: 'assistant', content: '', citations: [], pending: true },
    ]);
    const patch = (fn: (m: ChatMessage) => ChatMessage) =>
      this.messages.update((list) => [...list.slice(0, -1), fn(list[list.length - 1])]);
    this.scrollDown();
    this.abort = new AbortController();
    try {
      for await (const ev of this.api.chat(q, this.conversationId(), this.filters(), this.abort.signal)) {
        switch (ev.type) {
          case 'meta':
            this.conversationId.set(ev.conversation_id);
            patch((m) => ({ ...m, cached: ev.cached }));
            break;
          case 'sources':
            patch((m) => ({ ...m, sources: ev.sources }));
            break;
          case 'delta':
            patch((m) => ({ ...m, content: m.content + ev.text }));
            this.scrollDown();
            break;
          case 'error':
            patch((m) => ({ ...m, pending: false, error: ev.message }));
            break;
          case 'done':
            patch((m) => ({
              ...m, content: ev.answer, citations: ev.citations, pending: false, cached: ev.cached,
              usage: ev.usage, timings: ev.timings_ms,
            }));
            break;
        }
      }
    } catch (e) {
      if ((e as Error).name !== 'AbortError') patch((m) => ({ ...m, pending: false, error: String(e) }));
    } finally {
      patch((m) => ({ ...m, pending: false }));
      this.busy.set(false);
      if (isNew) await this.refreshConversations();
    }
  }

  totalMs(m: ChatMessage): number {
    return Object.values(m.timings ?? {}).reduce((a, b) => a + b, 0);
  }

  onKey(ev: KeyboardEvent) {
    if (ev.key === 'Enter' && !ev.shiftKey) {
      ev.preventDefault();
      this.ask();
    }
  }

  private scrollDown() {
    queueMicrotask(() => {
      const el = this.scroller()?.nativeElement;
      if (el) el.scrollTop = el.scrollHeight;
    });
  }
}
