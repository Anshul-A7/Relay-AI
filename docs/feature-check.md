# Feature check
Headless Chromium, Linux, simulated camera (still photo) and microphone (tone), local Supabase Auth v2.200.0.

| Feature | Result |
|---|---|
| Landing: scroll story, tap-to-speak, live mic meter | pass |
| Signed-out visitor is sent to sign in | pass |
| Create account (real Supabase Auth) | pass |
| Dashboard system check: camera and microphone | pass |
| Sidebar collapses and expands | pass |
| Turn on history | pass |
| Interpret: signed-in camera session, tracking, type to speak, pause, stop | pass |
| Listen: mic button, live waveform, stop | pass |
| Phrases: speak, add, remove | pass |
| History shows saved lines | pass |
| Teach Relay: record, save to server, delete | pass |
| Model page reports the true state | pass |
| Settings: theme switch | pass |
| Sign out, wrong password refused, sign in, history still there | pass |
| Email sign-in link | pass |
| Password reset by email, then sign in with the new password | pass |
| A second account does not see the first one's history | pass |
| Phone layout: menu drawer, mic, no sideways scroll | pass |
| Server refuses missing or forged tokens and accepts a real one | pass |

**Not covered:** sign translation (no trained model), hand tracking and phrase detection on real signing,
live captions and audible speech (no speech service in the headless browser), hosted Supabase, Windows.
