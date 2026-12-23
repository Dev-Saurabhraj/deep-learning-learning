# Deep Learning notes and labs (CS312B)

Unit-wise notes, 42 interactive labs, flash cards, quizzes and exam answers. Works offline.

## Start
Double-click `start.bat`, or run:

    npm install     (only the first time)
    npm start

Then open http://localhost:3000. If that port is busy, the terminal shows the next free one.

## Change the notes
The notes are plain text files in `public/content/`: `unit1.md` to `unit5.md` and `practice.md`. Save the file and reload the page.

- `## id | Title` starts a topic. `$...$` is maths. `==text==` is a highlight.
- `:::idea`, `:::exam`, `:::trap`, `:::work` start a box. `:::` ends it.
- `{{lab:gd}}` places a lab. Lab names are in `public/js/labs/index.js`.
- After `@cards`, write `question :: answer`.
- After `@quiz`, write `? question`, `+ right`, `- wrong`, `> reason`.

Progress and known cards are saved in the browser only.

## Put it online
    npm run build

This makes the `dist` folder: the whole site as plain files (about 4.5 MB). Upload that folder to any static host, such as Netlify, Cloudflare Pages or GitHub Pages. No server or settings are needed. After you change the notes, build and upload again.

## Built with
Node.js (no framework), Three.js for 3D, KaTeX for maths. The training engine is `public/js/lib/nn.js`.
