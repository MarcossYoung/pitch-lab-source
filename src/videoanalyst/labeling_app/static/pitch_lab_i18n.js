// Pitch Lab i18n: English is the source text (it stays in the HTML and in the code, so the page works if this file fails);
// Spanish is the second language. DICT maps a key to [English, Spanish]. {name} marks a parameter. Keys ending in
// .html are HTML (only our own tags: strong, br, kbd); their parameters are escaped. Stored data (labels.json, consent.json,
// sampler.json, players.json) is NEVER translated: point names, skip reasons and data keys stay English.
// Browser: window.PitchI18n. Node: require() gives the same object (tests/test_pitch_lab_i18n.cjs).
(function (root) {
  'use strict';
  const DICT = {
    // ---- page frame, top bar
    'title': ['Pitch Lab: mark rugby pitch lines on your own match video', 'Pitch Lab: marca las líneas de la cancha de rugby en el video de tu propio partido'],
    'lang.title': ['Switch to Spanish (Español)', 'Cambiar a inglés (English)'],
    'lang.aria': ['Language', 'Idioma'],
    'steps.aria': ['Steps', 'Pasos'],
    'step.1': ['1 Agree', '1 Acuerdo'], 'step.2': ['2 Video', '2 Video'], 'step.3': ['3 Frames', '3 Fotogramas'],
    'step.4': ['4 Label', '4 Marcar'], 'step.5': ['5 Check', '5 Revisar'], 'step.6': ['6 Send', '6 Enviar'],
    'src': ['Source code and credits', 'Código fuente y créditos'],
    'help.top': ['? Help', '? Ayuda'], 'help.top.title': ['Help (?)', 'Ayuda (?)'],
    'ok': ['OK', 'Aceptar'], 'close': ['Close', 'Cerrar'], 'cancel': ['Cancel', 'Cancelar'],
    'copy': ['Copy', 'Copiar'], 'copy.file': ['Copy {file}', 'Copiar {file}'], 'copy.done': ['Copied', 'Copiado'],
    'copy.manual': ['Select the text and press Ctrl+C (Cmd+C on a Mac)', 'Selecciona el texto y presiona Ctrl+C (Cmd+C en una Mac)'],
    'back': ['‹ Back', '‹ Atrás'],
    // ---- 1 welcome
    'w.h1': ['Help us teach a computer to see rugby pitches', 'Ayúdanos a enseñarle a una computadora a ver canchas de rugby'],
    'w.illusA.aria': ['Drawing of a pitch seen by a camera', 'Dibujo de una cancha vista por una cámara'],
    'w.illusB.aria': ['The same drawing with the pitch lines worked out and drawn on top', 'El mismo dibujo con las líneas de la cancha calculadas y dibujadas encima'],
    'w.h2': ['What you do (about 15 minutes):', 'Qué tienes que hacer (unos 15 minutos):'],
    'w.s1': ['Pick a match video from your computer. It is NOT uploaded.', 'Elige un video de un partido desde tu computadora. NO se sube a ningún lado.'],
    'w.s2': ['We choose about 12 frames from it.', 'Elegimos unos 12 fotogramas del video.'],
    'w.s3': ['On each frame, click 4 to 6 places where pitch lines cross.', 'En cada fotograma, haz clic en 4 a 6 lugares donde se cruzan las líneas de la cancha.'],
    'w.s4': ['See the pitch drawn over your video.', 'Mira la cancha dibujada sobre tu video.'],
    'w.s5': ['Download one small zip (about 5-10 MB) and email it to us.', 'Descarga un zip pequeño (de unos 5 a 10 MB) y envíanoslo por correo.'],
    'w.get.html': ['<strong>What you get:</strong> your frames with the full pitch drawn on them, plus a top-down view of where players stood: the page finds the players for you, you check them, and it shows the distances between them.<br><strong>Works for:</strong> rugby union and sevens, filmed from the side of the pitch, on a computer. Not for rugby league or football.',
      '<strong>Qué obtienes:</strong> tus fotogramas con toda la cancha dibujada encima, y además una vista desde arriba de dónde estaba cada jugador: la página encuentra a los jugadores por ti, tú los revisas y ella muestra las distancias entre ellos.<br><strong>Sirve para:</strong> rugby union y rugby 7, filmado desde un costado de la cancha, en una computadora. No sirve para rugby league ni para fútbol.'],
    'w.consent.html': ['<strong>Thank you for helping!</strong> When you are done, you can email the zip file to <strong>{sendTo}</strong>. That is all: no forms, no sign-up. Your video stays on your computer, and nothing is sent unless you email it.',
      '<strong>¡Gracias por ayudar!</strong> Cuando termines, puedes enviar el archivo zip por correo a <strong>{sendTo}</strong>. Eso es todo: sin formularios ni registros. Tu video se queda en tu computadora y no se envía nada a menos que tú lo mandes por correo.'],
    'w.foot': ['Your video stays on your computer.', 'Tu video se queda en tu computadora.'],
    'w.start': ['Start (Enter)', 'Empezar (Enter)'],
    // ---- 2 load video
    'l.h1': ['Choose your match video', 'Elige el video de tu partido'],
    'l.drag': ['Drag a video file here, or', 'Arrastra un archivo de video aquí, o'],
    'l.choose': ['Choose a video file...', 'Elige un archivo de video...'],
    'l.muted': ['MP4 works best. Large files are fine: nothing is uploaded.', 'MP4 funciona mejor. Los archivos grandes no son problema: no se sube nada.'],
    'l.help.sum': ['My video will not open', 'Mi video no se abre'],
    'l.help.p1.html': ['<strong>Large files.</strong> Any size is fine. The page reads only the moments it needs, straight from your disk. A two-hour file just takes a little longer to find frames in (up to about 3 minutes).',
      '<strong>Archivos grandes.</strong> Cualquier tamaño sirve. La página lee solo los momentos que necesita, directo desde tu disco. Con un archivo de dos horas tarda un poco más en encontrar fotogramas (hasta unos 3 minutos).'],
    'l.help.p2.html': ['<strong>Formats.</strong> MP4 (H.264) opens in every browser. MOV and MKV usually work. Some cameras and iPhones record in HEVC (H.265), which Firefox and some Windows computers cannot show: you hear the sound but see no picture. Camcorder files (.MTS, .M2TS), .AVI and .WMV do not open in browsers.',
      '<strong>Formatos.</strong> MP4 (H.264) se abre en todos los navegadores. MOV y MKV normalmente funcionan. Algunas cámaras y iPhones graban en HEVC (H.265), que Firefox y algunas computadoras con Windows no pueden mostrar: se oye el sonido pero no se ve la imagen. Los archivos de videocámara (.MTS, .M2TS), .AVI y .WMV no se abren en los navegadores.'],
    'l.help.p3.html': ['<strong>How to convert (free, about 10-30 minutes for a full match):</strong> install HandBrake (handbrake.fr), open your video, choose the preset "Fast 1080p30", make sure the format says MP4, and press Start. Then choose the new file here. You only need part of the match: in HandBrake you can convert just the first half.',
      '<strong>Cómo convertirlo (gratis, unos 10 a 30 minutos para un partido completo):</strong> instala HandBrake (handbrake.fr), abre tu video, elige el ajuste "Fast 1080p30", asegúrate de que el formato diga MP4 y presiona Start. Después elige aquí el archivo nuevo. Solo necesitas una parte del partido: en HandBrake puedes convertir solo el primer tiempo.'],
    'l.help.p4.html': ['<strong>Next time on an iPhone:</strong> Settings &gt; Camera &gt; Formats &gt; "Most Compatible" records MP4 that opens everywhere.',
      '<strong>La próxima vez, en un iPhone:</strong> Ajustes &gt; Cámara &gt; Formatos &gt; "Más compatible" graba MP4, que se abre en todos lados.'],
    'l.find': ['Find frames (Enter)', 'Buscar fotogramas (Enter)'],
    'v.opening': ['Opening your video (nothing is uploaded)...', 'Abriendo tu video (no se sube nada)...'],
    'v.1.t': ["That doesn't look like a video.", 'Eso no parece un video.'],
    'v.1.b': ['Choose a video file such as .mp4, .mov or .mkv.', 'Elige un archivo de video, por ejemplo .mp4, .mov o .mkv.'],
    'v.2.t': ["Your browser can't open this video.", 'Tu navegador no puede abrir este video.'],
    'v.2.b': ['It may use a format browsers don\'t support (camcorder .MTS, .AVI and .WMV files often don\'t). See "My video will not open" below for a free way to convert it to MP4.',
      'Puede que use un formato que los navegadores no admiten (los archivos .MTS de videocámara, .AVI y .WMV muchas veces no se abren). Mira "Mi video no se abre" más abajo para ver una forma gratuita de convertirlo a MP4.'],
    'v.3.t': ["We can hear this video but can't see the picture.", 'Se oye este video, pero no se ve la imagen.'],
    'v.3.b': ['This usually means it was recorded in HEVC (H.265), which this browser can\'t show. Try it in Safari (on a Mac), Chrome or Edge, or convert it to MP4 (H.264): see "My video will not open".',
      'Esto normalmente significa que se grabó en HEVC (H.265), que este navegador no puede mostrar. Pruébalo en Safari (en una Mac), Chrome o Edge, o conviértelo a MP4 (H.264): mira "Mi video no se abre".'],
    'v.another': ['Choose another file', 'Elegir otro archivo'],
    'v.convert': ['Show how to convert', 'Ver cómo convertirlo'],
    'v.ok': ['✓ Pictures read correctly', '✓ Las imágenes se leen bien'],
    'v.short': ['⚠ This video is short ({secs} s), so we\'ll pick fewer frames ({n}). A full half gives better variety.', '⚠ Este video es corto ({secs} s), así que elegiremos menos fotogramas ({n}). Un tiempo completo da más variedad.'],
    'v.lowres': ['⚠ This video is low resolution ({w} x {h}). Lines may be hard to see. It still helps if you can make out the lines.', '⚠ Este video tiene baja resolución ({w} x {h}). Puede costar ver las líneas. Aun así ayuda si logras distinguirlas.'],
    'v.use': ['Use it anyway', 'Usarlo de todos modos'],
    // ---- 3 picking frames
    'p.h1': ['Finding good frames in your video', 'Buscando buenos fotogramas en tu video'],
    'p.starting': ['Starting...', 'Empezando...'],
    'p.chosen': ['Chosen so far (they change as better ones turn up). Click a frame to swap it for another.', 'Elegidos hasta ahora (cambian a medida que aparecen mejores). Haz clic en un fotograma para cambiarlo por otro.'],
    'p.muted': ['We look for frames that are sharp, show plenty of pitch, have no replays or big graphics, and come from different parts of the match so the camera angles differ.',
      'Buscamos fotogramas nítidos, que muestren buena parte de la cancha, sin repeticiones ni gráficos grandes, y de distintos momentos del partido para que los ángulos de cámara sean variados.'],
    'p.cancel': ['Cancel and choose another video', 'Cancelar y elegir otro video'],
    'p.label': ['Start labelling (Enter)', 'Empezar a marcar (Enter)'],
    'p.thumb.alt': ['Frame at {time}', 'Fotograma en {time}'],
    'p.thumb.title': ['Swap this frame for another', 'Cambiar este fotograma por otro'],
    'p.progress': ['Looking at moment {k} of {total}   {eta}', 'Mirando el momento {k} de {total}   {eta}'],
    'p.eta.min': ['about a minute left', 'falta cerca de un minuto'],
    'p.eta.s': ['about {n} s left', 'faltan unos {n} s'],
    'p.eta.m': ['about {n} min left', 'faltan unos {n} min'],
    'p.slow': ['⚠ Your video is slow to search (large files on a USB or network drive can be). We found {n} good frames.', '⚠ Tu video es lento para buscar (los archivos grandes en una unidad USB o de red pueden serlo). Encontramos {n} fotogramas buenos.'],
    'p.useN': ['Use the {n} frames', 'Usar los {n} fotogramas'],
    'p.keep': ['Keep looking', 'Seguir buscando'],
    'p.none': ["We couldn't find any frames showing a pitch.", 'No pudimos encontrar ningún fotograma que muestre una cancha.'],
    'p.none2': ['Pitch Lab needs a rugby match filmed from the side, with the pitch lines visible.', 'Pitch Lab necesita un partido de rugby filmado desde un costado, con las líneas de la cancha visibles.'],
    'p.another': ['Choose another video', 'Elegir otro video'],
    'p.saving': ['Saving the chosen frames at full size...', 'Guardando los fotogramas elegidos en tamaño completo...'],
    'p.done': ['Done: {n} frames chosen.', 'Listo: se eligieron {n} fotogramas.'],
    'p.done.slow': ['Done: {n} frames chosen ({k} moments were too slow to read and were left out).', 'Listo: se eligieron {n} fotogramas ({k} momentos fueron demasiado lentos de leer y se dejaron fuera).'],
    'p.few': ['We found only {n} frames that look like a rugby pitch.', 'Solo encontramos {n} fotogramas que parecen una cancha de rugby.'],
    'p.few2': ['Is this a match filmed from the side? You can label these {n}, or try another video.', '¿Es un partido filmado desde un costado? Puedes marcar estos {n} o probar con otro video.'],
    'pa.title': ['Try a 90-second practice on a drawn pitch first?', '¿Quieres probar primero una práctica de 90 segundos en una cancha dibujada?'],
    'pa.body': ['It shows you exactly what to do.', 'Te muestra exactamente qué hacer.'],
    'pa.go': ['Practise (Enter)', 'Practicar (Enter)'],
    'pa.skip': ["Skip, I'll learn as I go", 'Omitir, aprenderé sobre la marcha'],
    'sw.none': ['No more frames to swap in', 'No quedan más fotogramas para cambiar'],
    'sw.needVideo': ['Swapping needs your video: choose it again on step 2', 'Para cambiar fotogramas se necesita tu video: elígelo otra vez en el paso 2'],
    'fin.title.one': ['Finish with 1 frame done?', '¿Terminar con 1 fotograma listo?'],
    'fin.title.other': ['Finish with {n} frames done?', '¿Terminar con {n} fotogramas listos?'],
    'fin.body': ['More frames help more, but {n} is useful.', 'Más fotogramas ayudan más, pero con {n} ya ayudas.'],
    'fin.keep': ['Keep going', 'Seguir'],
    'fin.finish': ['Finish now', 'Terminar ya'],
    // ---- practice
    'pr.right': ['Right: that is the {name}.', 'Correcto: ese cruce es {name}.'],
    'pr.close': ['Close, but that crossing is the {name}. Look at which line it is on.', 'Casi, pero ese cruce es {name}. Fíjate en qué línea está.'],
    'pr.miss': ['That spot is not where two lines cross. Use the magnifier to click the exact middle of a crossing.', 'Ese punto no está donde se cruzan dos líneas. Usa la lupa para hacer clic justo en el centro de un cruce.'],
    'pr.end.title': ['Practice finished', 'Práctica terminada'],
    'pr.end.body': ['{right} right, {wrong} to look at again. Now the same on your own frames.', '{right} correctos, {wrong} para revisar de nuevo. Ahora haz lo mismo en tus propios fotogramas.'],
    'pr.end.go': ['Start on my frames (Enter)', 'Empezar con mis fotogramas (Enter)'],
    // ---- 4 label screen
    'lb.practice': ['PRACTICE: drawn pitch', 'PRÁCTICA: cancha dibujada'],
    'lb.image.aria': ['Video frame. Click a place where two painted lines cross to put a marker.', 'Fotograma del video. Haz clic donde se cruzan dos líneas pintadas para poner un marcador.'],
    'lb.zoomOut.title': ['Zoom out (-)', 'Alejar (-)'], 'lb.zoomIn.title': ['Zoom in (+)', 'Acercar (+)'],
    'lb.fit': ['Fit', 'Ajustar'], 'lb.fit.title': ['Fit (0)', 'Ajustar (0)'], 'lb.100.title': ['100% (1)', '100% (1)'],
    'lb.zoomLabel': ['fit ({pct}%)', 'ajustar ({pct}%)'],
    'lb.afterFix': ['Fix points (E)', 'Corregir puntos (E)'],
    'lb.skipMsg': ["Skipping is fine. A frame you're unsure about is worth less than no frame. Why are you skipping?", 'Saltar un fotograma está bien. Un fotograma del que no estás seguro vale menos que ninguno. ¿Por qué lo saltas?'],
    'lb.skipOther.ph': ['Anything to add? (optional)', '¿Algo que agregar? (opcional)'],
    'lb.skipOther.aria': ['Other reason (optional)', 'Otro motivo (opcional)'],
    'lb.coachSkip': ['Skip tutorial', 'Omitir tutorial'],
    'lb.swapYes': ['Rename it', 'Cambiarle el nombre'],
    'lb.swapNo': ["No, it's right", 'No, está bien'],
    'lb.side.aria': ['Magnifier, pitch map and points', 'Lupa, mapa de la cancha y puntos'],
    'lb.loupe.aria': ['4 times magnifier', 'Lupa de 4 aumentos'],
    'lb.loupe.tip': ['4x magnifier. The cross marks the exact pixel. Arrow keys move the marker 1 px (Shift: 5 px).', 'Lupa 4x. La cruz marca el píxel exacto. Las flechas mueven el marcador 1 px (Shift: 5 px).'],
    'lb.loupe.move': ['Move over the image', 'Mueve el cursor sobre la imagen'],
    'lb.farTouch': ['FAR TOUCHLINE', 'LÍNEA DE BANDA LEJANA'],
    'lb.whichEnd': ['Which end is this?', '¿Qué extremo es este?'],
    'lb.diagram.aria': ['Top-down pitch, camera at the bottom: click the crossing that matches the marker', 'Cancha vista desde arriba, con la cámara abajo: haz clic en el cruce que corresponde al marcador'],
    'lb.nearTouch': ['NEAR TOUCHLINE (camera side)', 'LÍNEA DE BANDA CERCANA (cámara)'],
    'lb.cross.aria': ['Which crossings to show', 'Qué cruces mostrar'],
    'lb.easy': ['Easy crossings', 'Cruces fáciles'], 'lb.all': ['All', 'Todos'],
    'lb.search.ph': ['Type a name, Enter picks the first', 'Escribe un nombre; Enter elige el primero'],
    'lb.search.aria': ['Find a crossing by name', 'Buscar un cruce por nombre'],
    'lb.points': ['Points', 'Puntos'],
    'lb.undo': ['Undo (Z)', 'Deshacer (Z)'], 'lb.undo.title': ['Undo (Z or Ctrl+Z)', 'Deshacer (Z o Ctrl+Z)'],
    'lb.prev': ['← Prev (P)', '← Anterior (P)'], 'lb.prev.title': ['Previous frame (P)', 'Fotograma anterior (P)'],
    'lb.next': ['Next (N) →', 'Siguiente (N) →'], 'lb.next.title': ['Next frame (N)', 'Fotograma siguiente (N)'],
    'lb.skip': ['Skip this frame (U)', 'Saltar este fotograma (U)'],
    'lb.swap': ['Swap frame', 'Cambiar fotograma'],
    'lb.swap.title': ['Swap in a different frame from near the same time', 'Poner otro fotograma de un momento cercano'],
    'lb.finish': ['Finish now', 'Terminar ya'],
    'lb.practiceEnd': ['End practice', 'Terminar la práctica'],
    'lb.done': ['Done (Ctrl+Enter)', 'Listo (Ctrl+Enter)'],
    'lb.done.practice': ['Check practice (Ctrl+Enter)', 'Revisar práctica (Ctrl+Enter)'],
    'sb.practice': ['Practice', 'Práctica'],
    'sb.frame': ['Frame {n} of {total}', 'Fotograma {n} de {total}'],
    'sb.right': ['Right: {n} of 4', 'Correctos: {n} de 4'],
    'sb.handled': ['{n} of {total} handled', '{n} de {total} atendidos'],
    'sb.pts.one': ['1 point (min 4, aim 6)', '1 punto (mín. 4, ideal 6)'],
    'sb.pts.other': ['{n} points (min 4, aim 6)', '{n} puntos (mín. 4, ideal 6)'],
    'sb.pts.ok': ['{n} points ✓', '{n} puntos ✓'],
    'sb.left': ['about {n} min left', 'faltan unos {n} min'],
    'pt.none': ['No points yet.', 'Todavía no hay puntos.'],
    'pt.worst': ['CHECK THIS ONE', 'REVISA ESTE'],
    'w.spot': ['spot on', 'justo'], 'w.close': ['close', 'cerca'], 'w.check': ['check this one', 'revisa este'],
    'pt.loo': ['About {m} m from where your other points put it.', 'A unos {m} m de donde lo ponen tus otros puntos.'],
    'pt.hidden': ['hidden', 'tapado'], 'pt.H': ['H', 'H'],
    'pt.hide.title': ['Hidden by a player, but I am sure where it is (H)', 'Tapado por un jugador, pero sé con seguridad dónde está (H)'],
    'pt.del.title': ['Delete this point', 'Borrar este punto'],
    'pt.del.aria': ['Delete point {n}', 'Borrar el punto {n}'],
    'mk.hidden': [' hidden', ' tapado'], 'mk.check': [' check this one', ' revisa este'],
    'mk.pending': ['name it on the map', 'ponle nombre en el mapa'],
    'mk.pending.hidden': ['hidden, name it on the map', 'tapado, ponle nombre en el mapa'],
    'dg.legend': ['Dot: line crossing. Diamond: goal post base.', 'Círculo: cruce de líneas. Rombo: base de un poste.'],
    'dg.placed': ['{name} (placed)', '{name} (puesto)'],
    'dg.left': ['LEFT END', 'EXTR. IZQ.'], 'dg.right': ['RIGHT END', 'EXTR. DER.'],
    'hint.g': ['Goal post: now 1-4 (1 left-far, 2 left-near, 3 right-far, 4 right-near).', 'Poste: ahora 1-4 (1 izquierda-lejos, 2 izquierda-cerca, 3 derecha-lejos, 4 derecha-cerca).'],
    'hint.col': ['Line {n} across the pitch. Now 1-6 for the line along it.', 'Línea transversal {n}. Ahora 1-6 para la línea longitudinal.'],
    'hint.pending': ['Click the crossing on the map that matches the marker.', 'Haz clic en el cruce del mapa que corresponde al marcador.'],
    'hint.armed': ['Next click on the image places: {name} (Esc cancels)', 'El próximo clic en la imagen pondrá: {name} (Esc cancela)'],
    'hint.idle': ['Click the image first, then the same crossing here.', 'Primero haz clic en la imagen y luego en el mismo cruce aquí.'],
    'mt.none': ['No unplaced crossing matches that.', 'Ningún cruce sin poner coincide con eso.'],
    'n.pending': ['A marker has no name yet. Click its crossing on the map, or press Esc to cancel it.', 'Un marcador todavía no tiene nombre. Haz clic en su cruce en el mapa, o presiona Esc para cancelarlo.'],
    'n.already': ['"{name}" is already placed (point {n}). Delete it first if you want to click it again.', '"{name}" ya está puesto (punto {n}). Bórralo primero si quieres volver a marcarlo.'],
    'n.selected': ['{name} is already placed. It is selected: Delete removes it, arrow keys move it.', '{name} ya está puesto. Está seleccionado: Supr lo quita y las flechas lo mueven.'],
    'n.outside': ['That spot is outside the picture.', 'Ese punto está fuera de la imagen.'],
    'n.keys': ['Keys: a digit 1-9 then 1-6 for a crossing, or G then 1-4 for a goal post.', 'Teclas: un dígito del 1 al 9 y luego del 1 al 6 para un cruce, o G y luego del 1 al 4 para la base de un poste.'],
    'lc.choose': ['Choose a crossing on the pitch diagram first.', 'Primero elige un cruce en el diagrama de la cancha.'],
    'lc.outside': ['That click is outside the image.', 'Ese clic está fuera de la imagen.'],
    'a5.title': ['Can you add one more point?', '¿Puedes agregar un punto más?'],
    'a5.body': ['With 4 points the pitch can always be drawn, even if one click is wrong, so the page cannot check them. A 5th point lets it spot a mistake.', 'Con 4 puntos siempre se puede dibujar la cancha, aunque un clic esté mal, así que la página no puede comprobarlos. Un 5.º punto le permite detectar un error.'],
    'a5.add': ['Add another point (Enter)', 'Agregar otro punto (Enter)'],
    'a5.anyway': ['Done anyway', 'Terminar de todos modos'],
    'af.title': ['{sym} Frame {n} done: {grade} ', '{sym} Fotograma {n} listo: {grade} '],
    'af.meta': ['{n} points · {s} s', '{n} puntos · {s} s'],
    'af.check': ['Check the lines far from your clicks too: they should match.', 'Revisa también las líneas lejos de tus clics: deberían coincidir.'],
    'af.extra': ['{n} of {total} done. Your average is {avg} per frame.', '{n} de {total} listos. Tu promedio es de {avg} por fotograma.'],
    'af.avg.under': ['under a minute', 'menos de un minuto'], 'af.avg.min': ['about {n} min', 'unos {n} min'],
    'af.next': ['Next frame (Enter)', 'Siguiente fotograma (Enter)'],
    'af.all': ['See all your frames (Enter)', 'Ver todos tus fotogramas (Enter)'],
    'sk.title': ['Skip this frame?', '¿Saltar este fotograma?'],
    'sk.keep': ['Keep labelling', 'Seguir marcando'], 'sk.undo': ['Undo skip', 'Deshacer el salto'],
    'sk.done': ['Skipped ({reason}). That is fine.', 'Saltado ({reason}). No pasa nada.'],
    'sk.swap': ['Swap in a different frame', 'Poner otro fotograma'], 'sk.just': ['Just skip', 'Solo saltar'],
    'sk.r.0': ["Can't see enough lines", 'No se ven suficientes líneas'], 'sk.r.1': ['Too blurry', 'Está muy borroso'],
    'sk.r.2': ['Replay, close-up or graphics', 'Repetición, primer plano o gráficos'], 'sk.r.3': ["Can't tell which lines they are", 'No sé qué líneas son'],
    'sk.r.4': ['Camera is behind a goal', 'La cámara está detrás de los postes'], 'sk.r.5': ['Other', 'Otro'],
    'lv.title': ['You have a marker without a name.', 'Tienes un marcador sin nombre.'],
    'lv.body': ['Name it on the map first, or throw it away.', 'Ponle nombre primero en el mapa, o descártalo.'],
    'lv.name': ['Name it', 'Ponerle nombre'], 'lv.drop': ['Throw it away', 'Descartarlo'],
    'coach.n': ['{i} of 4. {text}', '{i} de 4. {text}'],
    'coach.0': ['This is a frame from your video. Find a spot where two painted lines cross: for example where the halfway line meets the far touchline.', 'Este es un fotograma de tu video. Busca un lugar donde se crucen dos líneas pintadas: por ejemplo, donde la línea de mitad de cancha se une con la línea de banda lejana.'],
    'coach.1': ['Click exactly on the middle of the crossing. The magnifier shows where you are. Arrow keys move the marker by one pixel.', 'Haz clic justo en el centro del cruce. La lupa te muestra dónde estás. Las flechas mueven el marcador un píxel.'],
    'coach.2': ['Now click the same crossing on this map. The map is the pitch seen from above, with your camera at the bottom.', 'Ahora haz clic en el mismo cruce en este mapa. El mapa es la cancha vista desde arriba, con tu cámara abajo.'],
    'coach.3': ['Do this 4 to 6 times, on crossings spread around the picture, not all on one line. Then press Done. Skipping a frame is fine.', 'Haz esto de 4 a 6 veces, en cruces repartidos por la imagen, no todos sobre una misma línea. Luego presiona Listo. Saltar un fotograma está bien.'],
    'coach.got': ['Got it', 'Entendido'], 'coach.next': ['Next', 'Siguiente'],
    // ---- feedback and grades (pitch_lab_core.js)
    'fb.near': ['This is very close to point {n}. Did you mean to click the same crossing twice?', 'Esto está muy cerca del punto {n}. ¿Querías hacer clic dos veces en el mismo cruce?'],
    'fb.pending': ['Now click the same crossing on the map (or press Esc to cancel).', 'Ahora haz clic en el mismo cruce en el mapa (o presiona Esc para cancelar).'],
    'fb.start': ['Click a spot where two painted lines cross.', 'Haz clic donde se crucen dos líneas pintadas.'],
    'fb.tip': ['Tip: the short dashes 15 m in from the touchline count as a line too. They give you the second line you need.', 'Consejo: las líneas discontinuas cortas a 15 m de la línea de banda también cuentan como una línea. Te dan la segunda línea que necesitas.'],
    'fb.few': ['{n} of 4 points. Keep going: pick crossings spread around the picture.', '{n} de 4 puntos. Sigue: elige cruces repartidos por la imagen.'],
    'fb.oneline': ['These points are all on one line. Add one on a different line, for example the 15 m dashes or a 22.', 'Estos puntos están todos en una misma línea. Agrega uno en otra línea, por ejemplo las líneas discontinuas de 15 m o una línea de 22.'],
    'fb.mirror': ['Your points look mirrored: left and right may be swapped. Left end = the end on your left as seen from the camera. Far touchline = the one away from the camera.', 'Tus puntos parecen reflejados: puede que la izquierda y la derecha estén invertidas. Extremo izquierdo = el extremo que queda a tu izquierda visto desde la cámara. Línea de banda lejana = la que está más lejos de la cámara.'],
    'fb.four': ['4 points: enough to draw the pitch, but a wrong click would go unnoticed. Add a 5th so the page can check.', '4 puntos: bastan para dibujar la cancha, pero un clic equivocado pasaría desapercibido. Agrega un 5.º para que la página pueda comprobarlo.'],
    'fb.five.off': ['One of your points disagrees with the others. Add a 6th point and the page can tell you which.', 'Uno de tus puntos no concuerda con los demás. Agrega un 6.º punto y la página podrá decirte cuál es.'],
    'fb.five.ok': ['5 points agree. Add a 6th to be sure.', 'Los 5 puntos concuerdan. Agrega un 6.º para mayor seguridad.'],
    'fb.swap': ['Point {n} fits much better as the {name}. Did you pick the wrong line?', 'El punto {n} encaja mucho mejor como {name}. ¿Elegiste la línea equivocada?'],
    'fb.post': ['Goal posts: click where the post meets the ground, not higher up the post or padding.', 'Postes: haz clic donde el poste toca el suelo, no más arriba en el poste o en su protección.'],
    'fb.far': ['Point {n} is far from where your other points put it. The usual cause: a 22 mixed up with a 10 m line, or left and right swapped.', 'El punto {n} está lejos de donde lo ponen tus otros puntos. La causa habitual: una línea de 22 confundida con una de 10 m, o la izquierda y la derecha invertidas.'],
    'fb.six.off': ['Check point {n} ({name}): it is about {m} m away from where your other points put it.', 'Revisa el punto {n} ({name}): está a unos {m} m de donde lo ponen tus otros puntos.'],
    'fb.some': ['Some of your points disagree. Look again at each crossing in the magnifier.', 'Algunos de tus puntos no concuerdan. Mira de nuevo cada cruce en la lupa.'],
    'fb.good': ['Good: your {n} points agree. Press Done, or add more if you like.', 'Bien: tus {n} puntos concuerdan. Presiona Listo, o agrega más si quieres.'],
    'fb.caveat': ['Agreeing points are a good sign, not proof: a point with the wrong name can still agree.', 'Que los puntos concuerden es buena señal, pero no una prueba: un punto con el nombre equivocado también puede concordar.'],
    'g.good': ['good fit', 'buen ajuste'], 'g.unchecked': ['done, unchecked', 'listo, sin comprobar'],
    'g.probably': ['probably fine', 'probablemente bien'], 'g.check': ['check this frame', 'revisa este fotograma'],
    'gt.good': ['Good fit. The drawn lines should sit on the painted lines.', 'Buen ajuste. Las líneas dibujadas deberían coincidir con las líneas pintadas.'],
    'gt.unchecked': ["Done, but unchecked: 4 points can't reveal a wrong click. If the drawn lines look right, it's fine.", 'Listo, pero sin comprobar: con 4 puntos no se nota un clic equivocado. Si las líneas dibujadas se ven bien, está bien.'],
    'gt.probably': ['Probably fine. Look at the drawn lines: do they match the painted lines?', 'Probablemente esté bien. Mira las líneas dibujadas: ¿coinciden con las líneas pintadas?'],
    'gt.check1': ['One point looks off: point {n} ({name}). The drawn lines will show it.', 'Un punto parece estar mal: el punto {n} ({name}). Las líneas dibujadas lo mostrarán.'],
    'gt.check0': ['One point looks off. The drawn lines will show it.', 'Un punto parece estar mal. Las líneas dibujadas lo mostrarán.'],
    'dc.few': ['Place at least 4 points before pressing Done (you have {n}), or skip this frame.', 'Pon al menos 4 puntos antes de presionar Listo (tienes {n}), o salta este fotograma.'],
    'dc.line': ["The pitch can't be drawn from these points: they are all on one line. Add a point on a different line (along and across the pitch).", 'No se puede dibujar la cancha con estos puntos: están todos en una misma línea. Agrega un punto en otra línea (a lo largo y a lo ancho de la cancha).'],
    // ---- names of lines and points (display only: stored names stay English)
    'ln.join': [' x ', ' × '],
    'ln.x.goal_line_a': ['left try line', 'línea de ensayo izquierda'], 'ln.x.five_m_a': ['left 5 m line', 'línea de 5 m izquierda'],
    'ln.x.twenty_two_a': ['left 22', 'línea de 22 izquierda'], 'ln.x.ten_m_a': ['left 10 m line', 'línea de 10 m izquierda'],
    'ln.x.halfway': ['halfway line', 'línea de mitad de cancha'], 'ln.x.ten_m_b': ['right 10 m line', 'línea de 10 m derecha'],
    'ln.x.twenty_two_b': ['right 22', 'línea de 22 derecha'], 'ln.x.five_m_b': ['right 5 m line', 'línea de 5 m derecha'],
    'ln.x.goal_line_b': ['right try line', 'línea de ensayo derecha'],
    'ln.y.touchline_a': ['far touchline', 'línea de banda lejana'], 'ln.y.five_m_touch_a': ['far 5 m dashes', 'discontinua de 5 m lejana'],
    'ln.y.fifteen_m_touch_a': ['far 15 m dashes', 'discontinua de 15 m lejana'], 'ln.y.fifteen_m_touch_b': ['near 15 m dashes', 'discontinua de 15 m cercana'],
    'ln.y.five_m_touch_b': ['near 5 m dashes', 'discontinua de 5 m cercana'], 'ln.y.touchline_b': ['near touchline', 'línea de banda cercana'],
    'ln.post.goal_post_a': ['left goal, far post base', 'poste izquierdo, base del poste lejano'], 'ln.post.goal_post_b': ['left goal, near post base', 'poste izquierdo, base del poste cercano'],
    'ln.post.goal_post_c': ['right goal, far post base', 'poste derecho, base del poste lejano'], 'ln.post.goal_post_d': ['right goal, near post base', 'poste derecho, base del poste cercano'],
    'al.corner': ['{lr} corner, {fn} side', 'esquina {lr}, lado {fn}'],
    'al.left': ['left', 'izquierda'], 'al.right': ['right', 'derecha'], 'al.far': ['far', 'lejano'], 'al.near': ['near', 'cercano'],
    // ---- 5 results
    'r.mark.aria': ['Click the frame to', 'Haz clic en el fotograma para'],
    'r.mark.lead': ['Click the frame to mark:', 'Haz clic en el fotograma para marcar:'],
    'r.teamA': ['Team A (1)', 'Equipo A (1)'], 'r.teamB': ['Team B (2)', 'Equipo B (2)'], 'r.ref': ['Ref (3)', 'Árbitro (3)'],
    'r.notPlayer': ['Not a player (4)', 'No es jugador (4)'], 'r.measure': ['Measure (M)', 'Medir (M)'], 'r.clear': ['Clear', 'Borrar todo'],
    'r.lines.on': ['Lines: On (V)', 'Líneas: Sí (V)'], 'r.lines.off': ['Lines: Off (V)', 'Líneas: No (V)'],
    'r.sum.one': ['Results: 1 frame labelled, {skipped} skipped. {good} good fit, {check} to check.', 'Resultados: 1 marcado, {skipped} saltados. {good} buen ajuste, {check} por revisar.'],
    'r.sum.other': ['Results: {n} frames labelled, {skipped} skipped. {good} good fit, {check} to check.', 'Resultados: {n} marcados, {skipped} saltados. {good} buen ajuste, {check} por revisar.'],
    'r.image.aria': ['Selected frame with the pitch drawn from your clicks', 'Fotograma seleccionado con la cancha dibujada a partir de tus clics'],
    'r.empty': ['No frames labelled yet. Label at least one frame to see the pitch drawn on it.', 'Todavía no has marcado ningún fotograma. Marca al menos uno para ver la cancha dibujada encima.'],
    'r.nameA': ['Team A name', 'Nombre del equipo A'], 'r.nameB': ['Team B name', 'Nombre del equipo B'],
    'r.nameA.ph': ['Team A name', 'Equipo A'], 'r.nameB.ph': ['Team B name', 'Equipo B'],
    'r.shirtA': ['Team A shirt colour', 'Color de la camiseta del equipo A'], 'r.shirtB': ['Team B shirt colour', 'Color de la camiseta del equipo B'],
    'r.pick': ['Pick shirt', 'Elegir camiseta'],
    'r.find': ['Find players (F)', 'Buscar jugadores (F)'], 'r.find.again': ['Find players again (F)', 'Buscar jugadores otra vez (F)'],
    'r.confirm': ['Players are right (C)', 'Los jugadores están bien (C)'], 'r.confirmed': ['✓ Players checked', '✓ Jugadores revisados'],
    'r.topdown': ['Top-down view', 'Vista desde arriba'],
    'r.gaps.on': ['Gaps: On', 'Huecos: Sí'], 'r.gaps.off': ['Gaps: Off', 'Huecos: No'],
    'r.map.aria': ['The players and distances you marked, seen from above', 'Los jugadores y las distancias que marcaste, vistos desde arriba'],
    'r.small.html': ['Assumes a 100 &times; 70 m pitch. A ~ means far from the points you clicked, so only a rough guide.', 'Supone una cancha de 100 &times; 70 m. Un ~ indica que está lejos de los puntos en que hiciste clic, así que es solo una guía aproximada.'],
    'r.thumbs.aria': ['Your frames', 'Tus fotogramas'],
    'r.legend.html': ['&#10003; good fit &nbsp; ! check &nbsp; &ndash; skipped', '&#10003; buen ajuste &nbsp; ! revisar &nbsp; &ndash; saltado'],
    'r.fit.sum': ['What "good fit" means', 'Qué significa "buen ajuste"'],
    'r.fit.p.html': ['The cyan lines are where the page thinks every painted line is, worked out only from your clicks. <strong>Good fit:</strong> the cyan lines sit on top of the painted lines across the whole picture, including lines you did not click. <strong>Check:</strong> a cyan line runs beside a painted line, or crosses it at an angle. That usually means one click is on the wrong crossing or has the wrong name. Small gaps far from the camera are normal.',
      'Las líneas celestes muestran dónde cree la página que está cada línea pintada, calculado solo a partir de tus clics. <strong>Buen ajuste:</strong> las líneas celestes quedan encima de las líneas pintadas en toda la imagen, incluso las que no marcaste. <strong>Revisar:</strong> una línea celeste va al lado de una línea pintada, o la cruza en ángulo. Normalmente significa que un clic está en el cruce equivocado o tiene el nombre equivocado. Es normal que haya pequeñas diferencias lejos de la cámara.'],
    'r.back': ['‹ Back to labelling', '‹ Volver a marcar'], 'r.edit': ['Edit this frame (E)', 'Editar este fotograma (E)'],
    'r.pn': ['P/N: previous/next', 'P/N: anterior/siguiente'], 'r.pictures': ['Save my pictures', 'Guardar mis imágenes'],
    'r.export': ['Send your labels (Enter)', 'Enviar tus marcas (Enter)'],
    'b.skipped': ['skipped', 'saltado'], 'b.notlab': ['not labelled', 'sin marcar'],
    'r.frameTitle': ['Frame {n}: {word}', 'Fotograma {n}: {word}'],
    'th.A': ['Click a player to make them Team A, or click at the feet of one that was missed.', 'Haz clic en un jugador para ponerlo en el equipo A, o haz clic en los pies de uno que no se detectó.'],
    'th.B': ['Click a player to make them Team B, or click at the feet of one that was missed.', 'Haz clic en un jugador para ponerlo en el equipo B, o haz clic en los pies de uno que no se detectó.'],
    'th.ref': ['Click the referee or an assistant.', 'Haz clic en el árbitro o en un asistente.'],
    'th.x': ['Click anything that is not a player: a coach, a spectator, a wrong box.', 'Haz clic en cualquier cosa que no sea un jugador: un entrenador, un espectador, un recuadro equivocado.'],
    'th.m': ['Click two spots to measure between them.', 'Haz clic en dos puntos para medir la distancia entre ellos.'],
    'tm.default': ['Team {t}', 'Equipo {t}'],
    'mh.shirt': ['Now click the shirt of one {team} player on the picture.', 'Ahora haz clic en la camiseta de un jugador de {team} en la imagen.'],
    'mh.second': ['Now click the second spot.', 'Ahora haz clic en el segundo punto.'],
    'ms.unsure': ['{n} marked "?": the shirt colour did not say which team. Choose Team A, Team B or Ref, then click each one.', '{n} con "?": el color de la camiseta no dejó claro el equipo. Elige Equipo A, Equipo B o Árbitro y luego haz clic en cada uno.'],
    'ms.team': ['width {w}, depth {d}, widest gap {g} ({a} to {b})', 'ancho {w}, profundidad {d}, hueco más amplio {g} ({a} a {b})'],
    'ms.more': ['mark one more player to see gaps', 'marca un jugador más para ver los huecos'],
    'ms.try': ['To nearest try line: {list}', 'Hasta la línea de ensayo más cercana: {list}'],
    'mk.off': ['That spot is not on the pitch.', 'Ese punto no está en la cancha.'],
    'mk.remove': ['Click on the box or dot you want to remove.', 'Haz clic en el recuadro o punto que quieres quitar.'],
    'mk.feet': ['That spot is not on the pitch. Click where the feet touch the grass.', 'Ese punto no está en la cancha. Haz clic donde los pies tocan el césped.'],
    'cf.note': ['Thank you. This frame’s players are now saved as checked by you.', 'Gracias. Los jugadores de este fotograma quedaron guardados como revisados por ti.'],
    'f.dl': ['Downloading the player finder, once: {got}...', 'Descargando el buscador de jugadores, solo esta vez: {got}...'],
    'f.dl2': ['Downloading the player finder, once: {got} of {total}...', 'Descargando el buscador de jugadores, solo esta vez: {got} de {total}...'],
    'f.finding': ['Finding players...', 'Buscando jugadores...'],
    'f.found': ['Found {n} people on the pitch. It misses some and mixes some up: check them, then press "Players are right".', 'Se encontraron {n} personas en la cancha. Se le pasan algunas y confunde otras: revísalas y luego presiona "Los jugadores están bien".'],
    'f.none': ['No players found on this frame. {hint}', 'No se encontraron jugadores en este fotograma. {hint}'],
    'f.manual': ['You can still mark players by hand: choose Team A, Team B or Ref, then click at their feet.', 'Aun así puedes marcar jugadores a mano: elige Equipo A, Equipo B o Árbitro y haz clic en sus pies.'],
    'f.broken': ['Finding players does not work here ({why}). {hint}', 'Aquí no funciona la búsqueda de jugadores ({why}). {hint}'],
    'f.r.file': ['the page was opened from a file on your computer', 'la página se abrió desde un archivo de tu computadora'],
    'f.r.old': ['this browser is too old', 'este navegador es demasiado antiguo'],
    'f.r.start': ['the finder could not start', 'no se pudo iniciar el buscador'],
    'f.r.load': ['its files could not be loaded', 'no se pudieron cargar sus archivos'],
    'f.r.run': ['it could not run: {msg}', 'no se pudo ejecutar: {msg}'],
    'tx.title.one': ['1 frame may have a wrong click.', '1 fotograma puede tener un clic equivocado.'],
    'tx.title.other': ['{n} frames may have a wrong click.', '{n} fotogramas pueden tener un clic equivocado.'],
    'tx.body': ['Fixing it takes about 30 seconds.', 'Corregirlo toma unos 30 segundos.'],
    'tx.fix': ['Fix it', 'Corregirlo'], 'tx.send': ['Send as it is', 'Enviar así como está'],
    // ---- 6 export
    'e.h1': ['Send your labels', 'Envía tus marcas'],
    'e.p': ["These frames go in the zip (untick any you'd rather not send):", 'Estos fotogramas van en el zip (desmarca los que prefieras no enviar):'],
    'e.h2': ['About the match (helps us; all optional)', 'Sobre el partido (nos ayuda; todo es opcional)'],
    'e.handle': ['Your name or nickname', 'Tu nombre o apodo'], 'e.contact': ['Email for questions', 'Correo para consultas'],
    'e.ground': ['Ground / club', 'Cancha / club'], 'e.date': ['Match date', 'Fecha del partido'],
    'e.size1': ['Pitch size if you know it: length', 'Tamaño de la cancha, si lo sabes: largo'], 'e.size2': ['m, width', 'm, ancho'], 'e.size3': ['m', 'm'],
    'e.publish': ['You may also show my frames outside the project team (for example in a talk, article or social post).', 'También pueden mostrar mis fotogramas fuera del equipo del proyecto (por ejemplo, en una charla, un artículo o una publicación en redes sociales).'],
    'e.code1': ['Your contribution code:', 'Tu código de contribución:'], 'e.code2': ['Keep it: you need it to ask for deletion.', 'Guárdalo: lo necesitas para pedir que se borre.'],
    'e.zip.sum': ["What's in the zip?", '¿Qué hay dentro del zip?'],
    'zip.1': ['frames/f<time in ms>.jpg: one picture per ticked frame', 'frames/f<tiempo en ms>.jpg: una imagen por cada fotograma marcado'],
    'zip.2': ['labels.json: your clicks (positions and line names)', 'labels.json: tus clics (posiciones y nombres de las líneas)'],
    'zip.3': ['consent.json: the details you typed above', 'consent.json: los datos que escribiste arriba'],
    'zip.4': ['players.json: the players you marked or the page found, their teams and which you checked (only if you used this)', 'players.json: los jugadores que marcaste o que encontró la página, sus equipos y cuáles revisaste (solo si usaste esto)'],
    'zip.5': ['sampler.json: how the frames were chosen, and simple session facts (timings, video length, browser)', 'sampler.json: cómo se eligieron los fotogramas y datos simples de la sesión (tiempos, duración del video, navegador)'],
    'e.frame': ['Frame {n} ({time})', 'Fotograma {n} ({time})'],
    'e.tick': ['Tick at least one frame to make a zip.', 'Marca al menos un fotograma para crear el zip.'],
    'e.big': ['This zip is {mb} MB, which some email services refuse (the limit is often 20-25 MB). Untick a few frames, or send it through a file-sharing link.', 'Este zip pesa {mb} MB, y algunos servicios de correo lo rechazan (el límite suele ser de 20 a 25 MB). Desmarca algunos fotogramas o envíalo mediante un enlace para compartir archivos.'],
    'e.zipSize': ['about {size}', 'unos {size}'],
    'e.making': ['Making the zip...', 'Creando el zip...'],
    'e.fail1': ["We couldn't build the zip. ", 'No pudimos crear el zip. '],
    'e.fail2': ['Close other tabs and try again. If it keeps failing, untick some frames and send two smaller zips.', 'Cierra otras pestañas e inténtalo de nuevo. Si sigue fallando, desmarca algunos fotogramas y envía dos zips más pequeños.'],
    'e.ready': ['Your zip is ready: {name} ({size}). Save it, then email it to us.', 'Tu zip está listo: {name} ({size}). Guárdalo y luego envíanoslo por correo.'],
    'e.mailBody': ['Hello, my Pitch Lab zip {name} is attached.', 'Hola, adjunto mi zip de Pitch Lab {name}.'],
    'e.link.or': ['or use this link', 'o usa este enlace'], 'e.link.save': ['Save the zip ({size})', 'Guardar el zip ({size})'],
    'e.saveCap': ['Save the zip', 'Guardar el zip'],
    'e.downloaded': ['✓ Downloaded: {name} ({size}), in your Downloads folder.', '✓ Descargado: {name} ({size}), en tu carpeta de Descargas.'],
    'e.declined': ['You said no to saving. Press "Save the zip" again when you are ready.', 'Dijiste que no a guardar. Presiona "Guardar el zip" de nuevo cuando quieras.'],
    'e.rate': ['A save is already waiting for your answer. Wait a moment, then try again.', 'Ya hay un guardado esperando tu respuesta. Espera un momento y vuelve a intentarlo.'],
    'e.unavail': ['Saving through this page is unavailable here; use the link, or the steps below.', 'Aquí no se puede guardar desde esta página; usa el enlace o los pasos de abajo.'],
    'e.nothingSent': ['Nothing is sent anywhere: the zip is only saved on your computer.', 'No se envía nada a ningún lado: el zip solo se guarda en tu computadora.'],
    'e.safari': ['Safari on a Mac may unzip the file for you. If you find a folder instead of a .zip, Control-click the folder, choose "Compress", and send that zip.', 'Safari en una Mac puede descomprimir el archivo por ti. Si encuentras una carpeta en lugar de un .zip, haz clic en la carpeta con la tecla Control, elige "Comprimir" y envía ese zip.'],
    'e.last': ['Last step: email it to us.', 'Último paso: envíanoslo por correo.'],
    'e.mail1': ['Open an email', 'Abrir un correo'],
    'e.mail2': ['(opens your mail app with the address and subject filled in)', '(abre tu app de correo con la dirección y el asunto ya escritos)'],
    'e.attach': ['Attach {name} from your Downloads folder.', 'Adjunta {name} desde tu carpeta de Descargas.'],
    'e.send': ['Send.', 'Envíalo.'],
    'e.byhand.html': ['Or send it to <strong>{sendTo}</strong> yourself, subject "{subject}".', 'O envíalo directamente a <strong>{sendTo}</strong> con el asunto "{subject}".'],
    'e.thanks.html': ['Thank you. Every frame from a new ground is a real help: {grounds}', 'Gracias. Cada fotograma de una cancha nueva es de gran ayuda: {grounds}'],
    'e.noFile': ["I didn't get a file", 'No me llegó ningún archivo'],
    'e.deleteAll': ['Delete everything from this browser', 'Borrar todo de este navegador'],
    'e.videoSafe': ['(your video file itself is never touched)', '(tu archivo de video nunca se toca)'],
    'e.fb.h2': ["The zip can't be saved here", 'El zip no se puede guardar aquí'],
    'e.fb.p1': ['This page is not allowed to save files in this window, so the zip option is unavailable here. You can still send everything by hand:', 'Esta página no puede guardar archivos en esta ventana, así que aquí no está disponible el zip. Aun así puedes enviar todo a mano:'],
    'e.fb.1.html': ['Open a new email to <strong>{sendTo}</strong> with the subject above.', 'Abre un correo nuevo para <strong>{sendTo}</strong> con el asunto de arriba.'],
    'e.fb.2': ['Press each Copy button below and paste the text into the email, one after another.', 'Presiona cada botón Copiar de abajo y pega el texto en el correo, uno tras otro.'],
    'e.fb.3': ['Save each picture below (right-click it, or Control-click on a Mac, choose "Save image as", keep the file name shown under it) and attach the pictures.', 'Guarda cada imagen de abajo (haz clic derecho sobre ella, o clic con Control en una Mac, elige "Guardar imagen como" y conserva el nombre de archivo que aparece debajo) y adjunta las imágenes.'],
    'e.fb.p2': ['Or open this page on a normal browser tab (download the page and open it from your computer), where the zip works.', 'O abre esta página en una pestaña normal del navegador (descarga la página y ábrela desde tu computadora), donde el zip sí funciona.'],
    'e.back': ['‹ Back to results', '‹ Volver a los resultados'],
    'e.makeZip': ['Download zip (Enter)', 'Descargar zip (Enter)'],
    'pic.save': ['Save {name} ({size})', 'Guardar {name} ({size})'], 'pic.btn': ['Save {name}', 'Guardar {name}'],
    'pic.title': ['Your pictures are ready', 'Tus imágenes están listas'],
    'pic.body': ['Your frames with the pitch drawn on them, as pictures to keep. If nothing saves, right-click (Control-click on a Mac) a frame on the Results screen and choose "Save image as".', 'Tus fotogramas con la cancha dibujada, como imágenes para conservar. Si no se guarda nada, haz clic derecho (clic con Control en una Mac) sobre un fotograma en la pantalla de Resultados y elige "Guardar imagen como".'],
    'd.title': ['Delete your frames and clicks from this browser?', '¿Borrar tus fotogramas y clics de este navegador?'],
    'd.body': ['Your video file is not touched. A zip you already downloaded is not affected.', 'Tu archivo de video no se toca. Un zip que ya descargaste no se ve afectado.'],
    'd.delete': ['Delete', 'Borrar'], 'd.done': ['Deleted.', 'Borrado.'],
    'd.done2': ['Everything Pitch Lab kept in this browser is gone.', 'Todo lo que Pitch Lab guardó en este navegador se borró.'],
    'rs.title': ['Welcome back.', 'Qué bueno verte de nuevo.'],
    'rs.l1': ['You have {done} of {total} frames done from your earlier video.', 'Tienes {done} de {total} fotogramas listos de tu video anterior.'],
    'rs.l2': ['Start over deletes the saved frames and clicks from this browser.', 'Empezar de nuevo borra los fotogramas y clics guardados en este navegador.'],
    'rs.go': ['Continue', 'Continuar'], 'rs.over': ['Start over', 'Empezar de nuevo'],
    // ---- blocks and warnings
    'blk.old.t': ['This browser is too old for Pitch Lab.', 'Este navegador es demasiado antiguo para Pitch Lab.'],
    'blk.old.p': ['Please use a current version of Chrome, Edge, Firefox or Safari.', 'Usa una versión actual de Chrome, Edge, Firefox o Safari.'],
    'blk.pc.t': ['Pitch Lab needs a computer.', 'Pitch Lab necesita una computadora.'],
    'blk.pc.p': ['Please open this link on a laptop or desktop with a mouse or trackpad. Clicking pitch lines accurately is not possible on a phone.', 'Abre este enlace en una laptop o computadora de escritorio con mouse o trackpad. En un celular no se puede hacer clic con precisión en las líneas de la cancha.'],
    'blk.copy': ['Copy link', 'Copiar enlace'],
    'small.html': ['<strong>Your window is a bit small.</strong> Make the browser window bigger (or press F11 for full screen). Nothing is lost.', '<strong>Tu ventana es un poco pequeña.</strong> Agranda la ventana del navegador (o presiona F11 para pantalla completa). No se pierde nada.'],
    'store.html': ['<strong>&#9888; Keep this tab open.</strong> This browser won\'t let the page save your progress, so closing or reloading the tab will lose your clicks.', '<strong>&#9888; Mantén esta pestaña abierta.</strong> Este navegador no deja que la página guarde tu avance, así que si cierras o recargas la pestaña perderás tus clics.'],
    // ---- help dialog
    'h.title': ['Help', 'Ayuda'],
    'h.h1': ['Which end is this?', '¿Qué extremo es este?'],
    'h.p1.html': ['Look at which way the pitch carries on. If the rest of the pitch (halfway, the other 22) is to the <strong>right</strong> of the try line you can see, it is the <strong>left end</strong>. If the pitch carries on to the <strong>left</strong>, it is the <strong>right end</strong>. The camera does not move, so the left end stays the left end even when the camera turns. If you still cannot tell, only click lines you are sure of, such as the halfway line and touchlines. If you can\'t tell which 22 it is, skip the frame. That\'s fine.',
      'Fíjate hacia dónde continúa la cancha. Si el resto de la cancha (la mitad, la otra línea de 22) está a la <strong>derecha</strong> de la línea de ensayo que ves, es el <strong>extremo izquierdo</strong>. Si la cancha continúa hacia la <strong>izquierda</strong>, es el <strong>extremo derecho</strong>. La cámara no cambia de lugar, así que el extremo izquierdo sigue siendo el izquierdo aunque la cámara gire. Si aun así no puedes saberlo, haz clic solo en líneas de las que estés seguro, como la línea de mitad de cancha y las líneas de banda. Si no sabes qué línea de 22 es, salta el fotograma. No pasa nada.'],
    'h.h2': ['Pick points that make a box, not a row', 'Elige puntos que formen un cuadro, no una fila'],
    'h.p2.html': ['You need at least two lines running along the pitch (for example the far touchline and the far 15 m dashes) <strong>and</strong> at least two lines running across it (for example halfway and a 22). You don\'t need the whole pitch: 4 to 6 crossings anywhere in the picture is enough, as long as they make a box.',
      'Necesitas al menos dos líneas que vayan a lo largo de la cancha (por ejemplo, la línea de banda lejana y la línea discontinua de 15 m lejana) <strong>y</strong> al menos dos líneas que la crucen (por ejemplo, la de mitad de cancha y una de 22). No necesitas toda la cancha: de 4 a 6 cruces en cualquier parte de la imagen bastan, siempre que formen un cuadro.'],
    'h.p3': ['Click a crossing only if you can see where both lines meet. If a player stands on it, leave it out, unless you can see the lines on both sides and are sure where they meet (then press H after naming it).', 'Haz clic en un cruce solo si ves dónde se juntan las dos líneas. Si hay un jugador encima, déjalo fuera, a menos que veas las líneas a ambos lados y tengas la certeza de dónde se juntan (entonces presiona H después de ponerle nombre).'],
    'h.p4': ['4 points are enough to draw the pitch, but cannot show a wrong click. From 5 points the page can spot a click that disagrees with the others. With 6 or more it can usually tell you which one.', '4 puntos bastan para dibujar la cancha, pero no pueden mostrar un clic equivocado. Desde 5 puntos la página puede detectar un clic que no concuerda con los demás. Con 6 o más, normalmente puede decirte cuál es.'],
    'h.p5': ["We only use the field of play: the try lines, touchlines, the lines between them, and the goal post bases. Lines behind the try line (the dead-ball line) are not used, because every ground's in-goal area is a different depth. Goal posts: click where the post (or its padding) meets the ground.", 'Solo usamos el campo de juego: las líneas de ensayo, las líneas de banda, las líneas que hay entre ellas y la base de los postes. No usamos las líneas detrás de la línea de ensayo (la línea de balón muerto), porque la zona de ensayo (in-goal) de cada cancha tiene una profundidad distinta. Postes: haz clic donde el poste (o su protección) toca el suelo.'],
    'h.keys': ['Keys', 'Teclas'],
    'h.k1a.html': ['<kbd>Z</kbd> or <kbd>Ctrl+Z</kbd>', '<kbd>Z</kbd> o <kbd>Ctrl+Z</kbd>'], 'h.k1b': ['undo', 'deshacer'],
    'h.k2b': ['cancel the marker that has no name yet', 'cancelar el marcador que aún no tiene nombre'],
    'h.k3a.html': ['<kbd>Delete</kbd>', '<kbd>Supr</kbd>'], 'h.k3b': ['remove the selected point', 'quitar el punto seleccionado'],
    'h.k4a': ['Arrow keys', 'Flechas'], 'h.k4b.html': ['move the marker 1 px (<kbd>Shift</kbd>: 5 px)', 'mover el marcador 1 px (<kbd>Shift</kbd>: 5 px)'],
    'h.k5a.html': ['<kbd>1</kbd>-<kbd>9</kbd> then <kbd>1</kbd>-<kbd>6</kbd>', '<kbd>1</kbd>-<kbd>9</kbd> y luego <kbd>1</kbd>-<kbd>6</kbd>'],
    'h.k5b': ['name the marker: line across (1 = left try line ... 9 = right try line), then line along (1 = far touchline ... 6 = near touchline). The numbers are on the map.', 'ponerle nombre al marcador: primero la línea transversal (1 = línea de ensayo izquierda ... 9 = línea de ensayo derecha) y luego la línea longitudinal (1 = línea de banda lejana ... 6 = línea de banda cercana). Los números están en el mapa.'],
    'h.k6a.html': ['<kbd>G</kbd> then <kbd>1</kbd>-<kbd>4</kbd>', '<kbd>G</kbd> y luego <kbd>1</kbd>-<kbd>4</kbd>'],
    'h.k6b': ['goal post base: 1 left-far, 2 left-near, 3 right-far, 4 right-near', 'base del poste: 1 izquierda-lejos, 2 izquierda-cerca, 3 derecha-lejos, 4 derecha-cerca'],
    'h.k7b': ["hidden by a player, but I'm sure where it is", 'tapado por un jugador, pero sé con seguridad dónde está'],
    'h.k8b': ['zoom in / out / fit / 100%', 'acercar / alejar / ajustar / 100%'],
    'h.k9a.html': ['Hold <kbd>Space</kbd> + drag', 'Mantén <kbd>Espacio</kbd> y arrastra'], 'h.k9b': ['move the picture', 'mover la imagen'],
    'h.k10b': ['previous / next frame', 'fotograma anterior / siguiente'],
    'h.k11b': ['skip this frame', 'saltar este fotograma'],
    'h.k12a.html': ['<kbd>Ctrl+Enter</kbd> (or <kbd>Cmd+Enter</kbd>)', '<kbd>Ctrl+Enter</kbd> (o <kbd>Cmd+Enter</kbd>)'], 'h.k12b': ['Done with this frame', 'terminar este fotograma'],
    'h.k13b': ['this help', 'esta ayuda'],
    'h.access': ['Pitch Lab needs you to see the video and point at lines. If that is hard for you, a helper can do the clicking while you identify the lines.', 'Pitch Lab necesita que veas el video y señales líneas. Si eso te resulta difícil, alguien puede ayudarte a hacer los clics mientras tú identificas las líneas.'],
    'h.again': ['Show the tutorial again', 'Ver el tutorial otra vez']
  };

  const EN = {}, ES = {};
  for (const k of Object.keys(DICT)) { EN[k] = DICT[k][0]; ES[k] = DICT[k][1]; }
  const STORE = 'pitchlab:lang';
  // Elements whose markup is pinned by tests/test_pitch_lab_build.py (no extra attributes allowed): done by id here instead of data-i18n.
  const BY_ID = { sourceLink: 'src' };
  let lang = 'en', cfg = {}, listeners = [];
  const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

  // t(key, params, forLang?, html?): the text in the current (or given) language. A parameter may be a function (resolved now,
  // so a nested name follows the language). {sendTo} and {grounds} always come from the build config.
  function t(key, p, forLang, html) {
    const L = forLang || lang, src = (L === 'es' ? ES : EN)[key];
    const s = src === undefined ? EN[key] : src;
    if (s === undefined) return key;
    const base = { sendTo: cfg.sendTo, grounds: L === 'es' && cfg.groundsLineEs ? cfg.groundsLineEs : cfg.groundsLine };
    return s.replace(/\{(\w+)\}/g, (m, name) => {
      let v = p && name in p ? p[name] : base[name];
      if (typeof v === 'function') v = v();
      if (v === undefined || v === null) return m;
      return html ? esc(v) : String(v);
    });
  }
  const tn = (key, n, p) => t(key + (n === 1 ? '.one' : '.other'), Object.assign({ n }, p));
  const byId = e => (typeof e === 'string' ? document.getElementById(e) : e);

  // ---- static elements: data-i18n (text), data-i18n-html (our own markup), data-i18n-attr="attr:key;attr:key"
  function applyEl(e) {
    const k = e.getAttribute('data-i18n'), h = e.getAttribute('data-i18n-html'), a = e.getAttribute('data-i18n-attr');
    if (k) e.textContent = t(k);
    if (h) e.innerHTML = t(h, null, null, true);
    if (a) for (const pair of a.split(';')) { const i = pair.indexOf(':'); if (i > 0) e.setAttribute(pair.slice(0, i).trim(), t(pair.slice(i + 1).trim())); }
  }
  // ---- dynamic text: set() remembers key and parameters so a language switch can redo it (only while the element still shows
  // what we put there).
  function set(e, key, p, html) {
    e = byId(e);
    if (key === null || key === undefined) { e._i18n = null; e.textContent = ''; return e; }
    if (html) e.innerHTML = t(key, p, null, true); else e.textContent = t(key, p);
    e._i18n = { key, p, html: !!html, text: html ? e.innerHTML : e.textContent };
    e.setAttribute('data-i18n-d', '');
    return e;
  }
  function setAttr(e, attr, key, p) {
    e = byId(e); const v = t(key, p);
    e.setAttribute(attr, v); (e._i18na || (e._i18na = {}))[attr] = { key, p, text: v };
    e.setAttribute('data-i18n-d', ''); return e;
  }
  function mk(tag, key, p, cls, html) { const e = document.createElement(tag); if (cls) e.className = cls; return set(e, key, p, html); }
  function refreshDyn() {
    for (const e of document.querySelectorAll('[data-i18n-d]')) {
      const r = e._i18n;
      if (r && (r.html ? e.innerHTML : e.textContent) === r.text) set(e, r.key, r.p, r.html);
      for (const a in e._i18na || {}) { const q = e._i18na[a]; if (e.getAttribute(a) === q.text) setAttr(e, a, q.key, q.p); }
    }
  }
  // hold(e): a function that puts e's current text back later (a "Copied" flash), in whatever language is on then.
  function hold(e) {
    const r = e._i18n && Object.assign({}, e._i18n), was = e.textContent;
    return () => { if (r) set(e, r.key, r.p, r.html); else if (e.hasAttribute('data-i18n')) applyEl(e); else e.textContent = was; };
  }

  function detect() {
    try { const v = localStorage.getItem(STORE); if (v === 'es' || v === 'en') return v; } catch (e) { /* storage may be blocked */ }
    const langs = (typeof navigator !== 'undefined' && (navigator.languages && navigator.languages.length ? navigator.languages : [navigator.language])) || [];
    return /^es/i.test(String(langs[0] || '')) ? 'es' : 'en';
  }
  function paint() {
    document.documentElement.lang = lang; document.title = t('title');
    for (const id in BY_ID) { const e = document.getElementById(id); if (e) e.textContent = t(BY_ID[id]); }
    for (const e of document.querySelectorAll('[data-i18n],[data-i18n-html],[data-i18n-attr]')) if (!e._i18n) applyEl(e);   // text set by set() is redone by refreshDyn
    refreshDyn();
    for (const s of document.querySelectorAll('#langBtn [data-l]')) s.classList.toggle('on', s.getAttribute('data-l') === lang);
  }
  function setLang(next, remember) {
    lang = next === 'es' ? 'es' : 'en';
    if (remember !== false) { try { localStorage.setItem(STORE, lang); } catch (e) { /* storage may be blocked */ } }
    if (typeof document !== 'undefined') { paint(); for (const fn of listeners) { try { fn(lang); } catch (e) { /* one listener must not stop the rest */ } } }
    return lang;
  }
  // init(config): pick the language (saved choice, else the browser's) and paint only when it is not English: the HTML is the
  // English source text.
  function init(config) {
    cfg = config || {};
    lang = detect();
    document.documentElement.lang = lang;
    if (lang !== 'en') paint(); else for (const s of document.querySelectorAll('#langBtn [data-l]')) s.classList.toggle('on', s.getAttribute('data-l') === 'en');
    const b = document.getElementById('langBtn');
    if (b) b.onclick = () => setLang(lang === 'es' ? 'en' : 'es');
  }
  const api = { DICT, EN, ES, BY_ID, t, tn, set, setAttr, mk, hold, applyEl, init, setLang, getLang: () => lang, onChange: fn => { listeners.push(fn); },
    configure: c => { cfg = c || {}; } };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.PitchI18n = api;
})(typeof window !== 'undefined' ? window : globalThis);
