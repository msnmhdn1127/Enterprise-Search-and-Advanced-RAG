import { DatePipe } from '@angular/common';
import { Component, OnInit, inject, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { firstValueFrom } from 'rxjs';
import { ApiService } from '../../core/api.service';
import { ConnectorInfo, Role, User } from '../../core/models';

@Component({
  selector: 'app-admin',
  imports: [FormsModule, DatePipe],
  template: `
    <div class="page">
      <h2>Users</h2>
      <table>
        <thead><tr><th>Email</th><th>Role</th><th>Groups</th><th></th></tr></thead>
        <tbody>
          @for (u of users(); track u.id) {
            <tr>
              <td>{{ u.email }}</td>
              <td>
                <select [ngModel]="u.role" (ngModelChange)="setRole(u, $event)">
                  @for (r of roles; track r) {
                    <option [value]="r">{{ r }}</option>
                  }
                </select>
              </td>
              <td><input #g [value]="u.groups.join(', ')" placeholder="engineering, sales" /></td>
              <td><button (click)="setGroups(u, g.value)">Save groups</button></td>
            </tr>
          }
        </tbody>
      </table>

      <h2>Connectors</h2>
      <p class="muted">Configured in connectors.yaml on the server. A sync runs in the background.</p>
      <table>
        <thead><tr><th>Name</th><th>Type</th><th>Last run</th><th>Status</th><th></th></tr></thead>
        <tbody>
          @for (c of connectors(); track c.name) {
            <tr>
              <td>{{ c.name }}</td>
              <td>{{ c.type }}</td>
              <td>{{ c.last_run_at ? (c.last_run_at | date: 'short') : 'never' }}</td>
              <td>{{ c.running ? 'running' : (c.last_status ?? '') }}</td>
              <td>
                <button (click)="sync(c, false)" [disabled]="c.running">Sync</button>
                <button (click)="sync(c, true)" [disabled]="c.running">Full resync</button>
              </td>
            </tr>
          } @empty {
            <tr><td colspan="5" class="muted">No connectors configured.</td></tr>
          }
        </tbody>
      </table>
      @if (error()) {
        <p class="error">{{ error() }}</p>
      }
    </div>
  `,
})
export class AdminPage implements OnInit {
  private api = inject(ApiService);
  readonly roles: Role[] = ['viewer', 'editor', 'admin'];
  readonly users = signal<User[]>([]);
  readonly connectors = signal<ConnectorInfo[]>([]);
  readonly error = signal<string | null>(null);

  async ngOnInit() {
    await this.refresh();
  }

  async refresh() {
    const [users, connectors] = await Promise.all([
      firstValueFrom(this.api.users()),
      firstValueFrom(this.api.connectors()),
    ]);
    this.users.set(users);
    this.connectors.set(connectors);
  }

  private async run(fn: () => Promise<unknown>) {
    this.error.set(null);
    try {
      await fn();
    } catch (e: unknown) {
      const detail = (e as { error?: { detail?: unknown } }).error?.detail;
      this.error.set(typeof detail === 'string' ? detail : 'Request failed');
    }
    await this.refresh();
  }

  setRole(u: User, role: Role) {
    return this.run(() => firstValueFrom(this.api.updateUser(u.id, { role })));
  }

  setGroups(u: User, value: string) {
    const groups = value.split(',').map((g) => g.trim()).filter(Boolean);
    return this.run(() => firstValueFrom(this.api.updateUser(u.id, { groups })));
  }

  sync(c: ConnectorInfo, full: boolean) {
    return this.run(() => firstValueFrom(this.api.syncConnector(c.name, full)));
  }
}
