-- Relay AI — Supabase Postgres + Private Storage Schema
-- Run once in: Supabase Dashboard -> SQL Editor -> New query -> Run.
-- Safe to re-run (idempotent). All tables use strict per-user Row-Level Security (RLS).

-- 1. Conversation History (synced text only — never raw webcam video)
create table if not exists public.history_items (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users(id) on delete cascade default auth.uid(),
  at bigint not null,
  text text not null check (char_length(text) between 1 and 500),
  source text not null check (source in ('signed', 'typed', 'heard')),
  created_at timestamptz not null default now()
);

create index if not exists history_items_user_at_idx
  on public.history_items (user_id, at desc);

alter table public.history_items enable row level security;

drop policy if exists "history_select_own" on public.history_items;
create policy "history_select_own" on public.history_items
  for select using (auth.uid() = user_id);

drop policy if exists "history_insert_own" on public.history_items;
create policy "history_insert_own" on public.history_items
  for insert with check (auth.uid() = user_id);

drop policy if exists "history_delete_own" on public.history_items;
create policy "history_delete_own" on public.history_items
  for delete using (auth.uid() = user_id);


-- 2. Saved Quick Phrases (synced per account)
create table if not exists public.quick_phrases (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users(id) on delete cascade default auth.uid(),
  text text not null check (char_length(text) between 1 and 200),
  position integer not null default 0,
  created_at timestamptz not null default now(),
  unique (user_id, text)
);

create index if not exists quick_phrases_user_pos_idx
  on public.quick_phrases (user_id, position asc);

alter table public.quick_phrases enable row level security;

drop policy if exists "phrases_select_own" on public.quick_phrases;
create policy "phrases_select_own" on public.quick_phrases
  for select using (auth.uid() = user_id);

drop policy if exists "phrases_insert_own" on public.quick_phrases;
create policy "phrases_insert_own" on public.quick_phrases
  for insert with check (auth.uid() = user_id);

drop policy if exists "phrases_update_own" on public.quick_phrases;
create policy "phrases_update_own" on public.quick_phrases
  for update using (auth.uid() = user_id) with check (auth.uid() = user_id);

drop policy if exists "phrases_delete_own" on public.quick_phrases;
create policy "phrases_delete_own" on public.quick_phrases
  for delete using (auth.uid() = user_id);


-- 3. Consented Teach Relay Recordings (strictly opt-in via consent switch)
create table if not exists public.recordings (
  id text primary key,
  user_id uuid not null references auth.users(id) on delete cascade default auth.uid(),
  signer_code text not null check (char_length(signer_code) between 1 and 40),
  english_text text not null check (char_length(english_text) between 1 and 500),
  gloss text[] not null default '{}',
  storage_path text not null,
  content_type text not null default 'video/webm',
  size_bytes bigint not null default 0,
  consented boolean not null default true check (consented = true),
  created_at timestamptz not null default now()
);

create index if not exists recordings_user_created_idx
  on public.recordings (user_id, created_at desc);

alter table public.recordings enable row level security;

drop policy if exists "recordings_select_own" on public.recordings;
create policy "recordings_select_own" on public.recordings
  for select using (auth.uid() = user_id);

drop policy if exists "recordings_insert_own" on public.recordings;
create policy "recordings_insert_own" on public.recordings
  for insert with check (auth.uid() = user_id);

drop policy if exists "recordings_delete_own" on public.recordings;
create policy "recordings_delete_own" on public.recordings
  for delete using (auth.uid() = user_id);


-- 4. Private Storage Bucket for consented Teach Relay video clips
insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
values (
  'teach-clips',
  'teach-clips',
  false,
  52428800,
  array['video/webm', 'video/mp4', 'video/quicktime']
)
on conflict (id) do update
set public = false,
    file_size_limit = 52428800,
    allowed_mime_types = array['video/webm', 'video/mp4', 'video/quicktime'];

drop policy if exists "teach_clips_read_own" on storage.objects;
create policy "teach_clips_read_own" on storage.objects
  for select using (
    bucket_id = 'teach-clips'
    and auth.uid()::text = (storage.foldername(name))[1]
  );

drop policy if exists "teach_clips_upload_own" on storage.objects;
create policy "teach_clips_upload_own" on storage.objects
  for insert with check (
    bucket_id = 'teach-clips'
    and auth.uid()::text = (storage.foldername(name))[1]
  );

drop policy if exists "teach_clips_delete_own" on storage.objects;
create policy "teach_clips_delete_own" on storage.objects
  for delete using (
    bucket_id = 'teach-clips'
    and auth.uid()::text = (storage.foldername(name))[1]
  );
