# AI DJ roadmap

**The goal:** remixes that stand up next to a professional DJ's.

Newest listener feedback goes first: it outranks everything below it.

## Waiting to hear back

- Drops rebuilt on 101 measured ones: the chorus's loop held under the whole drop, chords that change on the song's own eighth, a bass without holes,
  a riff that repeats and then answers, a softer clap, a brighter middle, a smaller step into the drop: measured, not heard.
- Drops cleared to a beat, one bass, one stab and the singer, with a harder kick, for every dance style but tropical: measured, not heard.
- Every dance style rebuilt with its own drop, running order and speed, after Zedd's "Clarity": measured, not heard.
- Loudness in one line, line-ups made to fit each song's instruments and groove, key that follows the speed: measured, not heard.
- Tropical drops with a real lift, a slow pulse for slow songs, a sung last drop (after Kygo's Often): measured, not heard.
- Recorded instruments, three line-ups per style, leads that change hands and answer each other, fills: measured, not heard.
- New chords in the drop where the style and the singer allow, drops that grow, a bigger last drop, hardstyle's reverse bass: measured, not heard.
- Each club style's own verse, lift and build, and drops narrowed to club-record width: measured, not heard.
- The song's own instruments as a colour behind the style, or in front when chosen (*Drop sound*).
- The drop rebuilt from two DJ sets, and the new Country EDM style.
- The rebuilt drop (EDM and Avicii style) and looser vocal phrasing: measured against a hit remix, not heard.
- EDM with more bass and a proper ending; tropical house rebuilt from Kygo breakdowns.
- AI producer after the fix: not yet tried with a real key.

## Next

1. **Chorus starts.** The weakest part. On seven songs never used for tuning (14 starts), sound plus the hook line put
   6 within 1.3 bars of the truth and 10 within two; sound alone 6 and 8. "The longest passage of words sung twice"
   looked like a clear win on tuned songs and on the first four new ones, then lost it all on the last three
   (5 and 9 in total), so it was taken out. An eighth song was left out: nobody could say from its words what the chorus was.
   When it is wrong, the user can type where the chorus starts; one time is enough, the other is found from it.
2. **Preview.** A change to a remix now takes about 40 s instead of 90, so a separate 30-second preview matters less.
3. **Techno** has no published breakdown behind its drop yet; the other club styles do or use only their own instruments.
4. **Windows build** of the packaged app has never been run by us; the Linux one passes its self-test.

## Done

- Two reviews of all the code (December 2026): 32 faults fixed, checked with tests or in the browser.
- Bass is gone from every style's build, and the bass and treble controls work on dance remixes.
- "Late" beats in dance verses were the detector guessing at soft sounds: hits land within 10 ms of the grid.
- Pitched voices and plain speed changes keep the singer in the middle (she used to be smeared to the sides).
- Acoustic, celtic and other styles without a drum kit no longer get drum fills or a shaker as loud as a kit.
- "Chorus starts at": say where the chorus is when the app guesses wrong.
- Twelve club styles have drops that arrive, grow after eight bars and use their own sounds, not the same saws.
- Drops are finished like club records: tone and loudness against 65 drops from two DJ sets, no clipping in MP3s.
- Progress with time left, Cancel, saved remixes and presets, "play the drop", "change one thing" buttons.
- Changing a remix reuses the slow work; the lyrics are kept beside the stems.
- Damaged, silent and too short files get a plain message.
- Updating with the install line also brings new parts the app needs (it could miss them before).
- The chorus is found by its words: lines that come back, and the song's title.
- Drops matched to the song: instruments, rhythm, tuning.
- Fast songs keep one speed: passages the beat detector counted in half time used to play twice as fast.
- Voice joins between sung lines ("this is much better"); each drop ends on a hit.
- Vocal timing: words land on the beat (median lateness 20 ms to 0), with a Timing slider.
- One-line Windows installer and updater.
- Crowd drop: one tune on one rhythm, hard pump, the chorus sung over the drop, a bigger second drop.
- Progressive house (Avicii style): guitar verses, piano and saws in the drop.
- Songs are only separated once, even after closing the app (last five kept).
- AI producer fixed: request within Claude's limits, time limit, Cancel, plain errors.
- Memory: full remix peaks near 5 GB instead of filling a 16 GB computer.
- Tropical house from published breakdowns of Kygo's songs; fuller bass; endings that ring out.
- Dance form measured from a real hit remix; close, dry vocals.
- Desktop app, voice changer, remix types, mash-ups, part editor.

## What listeners said

- Drops "don't make me want to party", "random instruments just playing"; of three versions "prob C" (the chorus sung from the
  first beat), but "too much instruments and not enough beat". The stripped one: "better", still "a bit tame", needs "umph".
- House drop "doesn't sound great", most drops "meh", and every remix of a song had the same style and the same "electric
  piano" (it was an organ, heard in the song and put in front everywhere). Styles should differ in instruments, flow and
  speed, and drops should be more defined. They sent Zedd's "Clarity" as the example.
- "This is getting seriously good." Drops should use different instruments on different songs, matching the song.
- "Getting much better", but the voice was cut mid-line where a drop ended, and it must work for other songs
  too. Joins now follow sung lines, and choruses are found by what repeats, not by what is loud.
- The rest of that section (first drop, bars 9-16) was "not at all in part with the song": the voice was
  missing there. In the DJ sets they sent, the singer is over the full drop in exactly those bars.
- Chopped-up vocals answering the lead in the drop: "very weird", "very random". Removed; keep the tune going.
- Both keys work for "Young and Beautiful"; two semitones up is good.
- Tightened vocals were still a bit stiff: phrases now move whole and keep most of their inner feel.
- The first Avicii drop felt like "just a mix of instruments": make it danceable, bigger, something a
  crowd goes off to, and make it belong to the song. (Its lead was an invented riff; now it is her tune.)
- `install.ps1` worked on a new Windows PC.
- Avicii version: "getting a lot better"; vocal timing can still improve, and a pitch change is welcome if it helps.
- Singer and music must speed up together; no beat tacked on before the intro.
- Vocals sounded distant and the remix did not flow.
- EDM needs more bass on the drop; the ending must not chop off.
- The first tropical version did not sound like tropical house.
- "Sped up dance EDM like avicii."
