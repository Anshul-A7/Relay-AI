# Accounts with Supabase
Without these settings Relay runs in guest mode: everything works, with no sign-in.

1. Create a project at supabase.com.
2. In `.env` (created by the first START.bat run; add the lines if they are missing):
   ```
   SUPABASE_URL=https://YOUR-PROJECT.supabase.co
   SUPABASE_PUBLISHABLE_KEY=sb_publishable_...
   ```
   Use the **publishable** key. Never put a secret or service_role key here.
3. Supabase dashboard > Authentication > URL Configuration: Site URL `http://localhost:8000`,
   Redirect URLs `http://localhost:8000/**` (add your public URL when deployed).
4. **Email:** the built-in sender only delivers to your organisation's team members and is tightly
   rate-limited. For testing, either sign up with your own team email or turn off "Confirm email"
   (Authentication > Providers > Email). For real users, set up custom SMTP.
5. Restart START.bat.

How it works: the browser signs in with supabase-js; the server asks Supabase who owns each token before it
opens a camera session or touches recordings (cached for 60 s, so sign-out reaches the server within a
minute). Page redirects are convenience only. Recordings are filtered per account. History and phrases are
stored per account in the browser, not in Supabase, so they do not sync between devices. No tables or SQL needed.
