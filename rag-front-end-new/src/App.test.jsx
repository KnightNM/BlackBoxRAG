import { render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, expect, test, vi } from 'vitest';
import App from './App.jsx';

beforeEach(() => {
  global.fetch = vi.fn().mockResolvedValue({
    ok: true,
    status: 200,
    json: async () => ({ documents: 0, sizeMB: 0, collections: [] }),
  });
});

afterEach(() => {
  vi.restoreAllMocks();
});

test('renders the research interface and checks API status', async () => {
  render(<App />);
  expect(screen.getByRole('heading', { name: /research.*analyze.*extract/i })).toBeInTheDocument();
  expect(screen.getByRole('button', { name: /start research/i })).toBeDisabled();
  await waitFor(() => expect(global.fetch).toHaveBeenCalledWith(
    'http://localhost:8000/api/storage',
    expect.objectContaining({ signal: expect.any(AbortSignal) }),
  ));
});
