import { Component, inject } from '@angular/core';
import { RouterLink, RouterLinkActive, RouterOutlet } from '@angular/router';
import { AuthService } from './core/auth.service';

@Component({
  selector: 'app-root',
  imports: [RouterOutlet, RouterLink, RouterLinkActive],
  template: `
    @if (auth.isLoggedIn()) {
      <nav class="top">
        <span class="brand">Knowledge Search</span>
        <a routerLink="/chat" routerLinkActive="active">Ask</a>
        <a routerLink="/documents" routerLinkActive="active">Documents</a>
        @if (auth.isAdmin()) {
          <a routerLink="/admin" routerLinkActive="active">Admin</a>
        }
        <span class="spacer"></span>
        <span class="muted">{{ auth.user()?.email }} · {{ auth.user()?.role }}</span>
        <button class="link" (click)="auth.logout()">Sign out</button>
      </nav>
    }
    <router-outlet />
  `,
  styles: `
    .top { display: flex; align-items: center; gap: 16px; height: 52px; padding: 0 16px;
           border-bottom: 1px solid var(--line); background: var(--surface); }
    .brand { font-weight: 600; margin-right: 8px; }
    .top a { color: var(--text-2); text-decoration: none; font-size: 14px; }
    .top a.active { color: var(--accent); font-weight: 600; }
    .spacer { flex: 1; }
    .muted { font-size: 13px; }
  `,
})
export class App {
  readonly auth = inject(AuthService);
}
