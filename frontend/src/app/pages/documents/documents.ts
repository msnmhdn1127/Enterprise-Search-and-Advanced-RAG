import { DatePipe } from '@angular/common';
import { Component, OnInit, inject, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { firstValueFrom } from 'rxjs';
import { ApiService } from '../../core/api.service';
import { AuthService } from '../../core/auth.service';
import { DocumentInfo } from '../../core/models';

@Component({
  selector: 'app-documents',
  imports: [FormsModule, DatePipe],
  template: `
    <div class="page">
      <h2>Documents</h2>
      @if (auth.canIngest()) {
        <form class="card upload" (ngSubmit)="upload()">
          <input type="file" (change)="pick($event)" accept=".pdf,.docx,.html,.htm,.md,.txt,.eml" />
          <input name="acl" [(ngModel)]="acl" placeholder="Access, e.g. group:engineering (empty = everyone)" />
          <input name="tags" [(ngModel)]="tags" placeholder="Tags, comma-separated" />
          <button class="primary" [disabled]="!file() || busy()">Upload</button>
          @if (message()) {
            <span class="muted">{{ message() }}</span>
          }
        </form>
      }
      <table>
        <thead><tr><th>Title</th><th>Source</th><th>Access</th><th>Chunks</th><th>Updated</th><th></th></tr></thead>
        <tbody>
          @for (d of docs(); track d.id) {
            <tr>
              <td>
                @if (d.uri && d.uri.startsWith('http')) {
                  <a [href]="d.uri" target="_blank" rel="noopener">{{ d.title }}</a>
                } @else {
                  {{ d.title }}
                }
              </td>
              <td>{{ d.source }}</td>
              <td class="acl">{{ d.acl.join(', ') }}</td>
              <td>{{ d.chunk_count }}</td>
              <td>{{ d.updated_at | date: 'MMM d, y' }}</td>
              <td>
                @if (auth.canIngest()) {
                  <button class="icon" (click)="remove(d)" aria-label="Delete document">×</button>
                }
              </td>
            </tr>
          } @empty {
            <tr><td colspan="6" class="muted">No documents you can access yet.</td></tr>
          }
        </tbody>
      </table>
    </div>
  `,
  styles: `
    .upload { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-bottom: 16px; }
    .upload input[name=acl] { min-width: 320px; }
    .acl { font-size: 12px; color: var(--muted); }
  `,
})
export class DocumentsPage implements OnInit {
  private api = inject(ApiService);
  readonly auth = inject(AuthService);
  readonly docs = signal<DocumentInfo[]>([]);
  readonly file = signal<File | null>(null);
  readonly busy = signal(false);
  readonly message = signal<string | null>(null);
  acl = '';
  tags = '';

  async ngOnInit() {
    await this.refresh();
  }

  async refresh() {
    this.docs.set(await firstValueFrom(this.api.documents()));
  }

  pick(ev: Event) {
    this.file.set((ev.target as HTMLInputElement).files?.[0] ?? null);
  }

  async upload() {
    const f = this.file();
    if (!f) return;
    this.busy.set(true);
    this.message.set(null);
    try {
      const r = await firstValueFrom(this.api.upload(f, this.acl, this.tags));
      this.message.set(`${f.name}: ${r.status}, ${r.chunks} chunks`);
      await this.refresh();
    } catch (e: unknown) {
      const detail = (e as { error?: { detail?: unknown } }).error?.detail;
      this.message.set(typeof detail === 'string' ? detail : 'Upload failed');
    } finally {
      this.busy.set(false);
    }
  }

  async remove(d: DocumentInfo) {
    if (!confirm(`Delete "${d.title}" from the index?`)) return;
    await firstValueFrom(this.api.deleteDocument(d.id));
    await this.refresh();
  }
}
