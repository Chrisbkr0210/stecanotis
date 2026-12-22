// Quatre gestes, liés au défilement. Navigateur récent : le mouvement tourne à part (ViewTimeline), fluide même si le PC rame. Sinon : même mouvement réglé à la main.
const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)], calme = matchMedia("(prefers-reduced-motion: reduce)").matches || innerHeight < 480;
document.documentElement.classList.add(calme ? "calme" : "anime");
// ecran tourne ou fenetre redimensionnee au-dela d'un seuil : on recharge, le navigateur garde la place
for (const q of ["(max-width: 1023px)", "(max-width: 599px)", "(max-height: 479.9px)"]) matchMedia(q).addEventListener("change", () => document.activeElement?.id === "votre-nom" || location.reload());
if (!calme) {
  const VT = window.ViewTimeline, main = [];
  const suivre = (course, liste) => {
    const c = $(course), t = VT && new VT({ subject: c, axis: "block" });
    for (const [s, kf] of liste) for (const n of $$(s, c)) {
      if (t) n.animate(kf, { timeline: t, rangeStart: "contain 0%", rangeEnd: "contain 100%", fill: "both", easing: "linear" });
      else { const a = n.animate(kf, { duration: 1000, fill: "both", easing: "linear" }); a.pause(); main.push([c, a]); }
    }
  };
  const o = (...p) => p.map(([offset, opacity]) => ({ offset, opacity })), haut = matchMedia("(max-width: 1023px)").matches, T = matchMedia("(max-width: 599px)").matches;
  // tirer une lingette : l'image suivante arrive avant que la précédente parte
  suivre("#seau-c", [[".l1", o([0, 1], [.24, 1], [.27, 0], [1, 0])], [".l2", o([0, 0], [.2, 0], [.24, 1], [.5, 1], [.53, 0], [1, 0])], [".l3", o([0, 0], [.46, 0], [.5, 1], [.8, 1], [.83, 0], [1, 0])], [".l4", o([0, 0], [.76, 0], [.8, 1], [1, 1])]]);
  // passer le tampon : la fenêtre avance, son contenu recule d'autant, le tampon couvre le bord
  const ax = haut ? "Y" : "X", d0 = .1, d1 = .82, k = (a, b) => [{ transform: `translate${ax}(${a})` }, { offset: d0, transform: `translate${ax}(${a})` }, { offset: d1, transform: `translate${ax}(${b})` }, { transform: `translate${ax}(${b})` }];
  suivre("#poussiere-c", [[".fenetre", k("-100%", "calc(-1 * var(--fin))")], [".dedans", k("100%", "var(--fin)")], [".tampon", k(`calc(var(--fin) - 100 * ${haut ? "var(--svh)" : "1vw"})`, "0px")], [".avant", o([0, 1], [d0, 1], [haut ? .18 : .34, haut ? 0 : 1], [1, haut ? 0 : 1])], [".deux", o([0, 0], [.8, 0], [.9, 1], [1, 1])]]);
  suivre("#mousses-c", [[".descend", [{ transform: `translateY(${T ? -30 : innerHeight < 700 ? -40 : -64}px)` }, { offset: .8, transform: "none" }, { transform: "none" }]]]);
  const e = [0, .3, .52, .74, 1], pas = .78 * !T;
  suivre("#disques-c", [[".tourne", [{ transform: "scale(1.06) rotate(-90deg)" }, { offset: .1, transform: "scale(1) rotate(-90deg)" }, { offset: .28, transform: "none" }, { transform: "none" }]], [".ombre.large", o([0, 1], [.1, 0], [1, 0])], [".ombre:not(.large)", o([0, 0], [.1, 1], [1, 1])],
    ...[0, 1, 2, 3].flatMap((i) => { const a = e[i], b = e[i + 1], f = .03, v = (n, bas) => [n, o(...(i ? [[0, bas], [a, bas], [a + f, 1]] : [[0, 1]]), ...(i < 3 ? [[b, 1], [b + f, bas], [1, bas]] : [[1, 1]]))]; return [v(".e" + i, pas), [".d" + i, o(...(i ? [[0, 0], [a, 0], [a + f, 1]] : [[0, 1]]), ...(i < 3 ? [[b + f, 1], [Math.min(b + f + .01, .99), 0], [1, 0]] : [[1, 1]]))]]; })]);
  if (main.length) { let v = 0; const regler = () => { v = 0; for (const [c, a] of main) { const r = c.getBoundingClientRect(), n = r.height - innerHeight; if (r.bottom > -innerHeight && r.top < innerHeight * 2) a.currentTime = Math.min(1, Math.max(0, -r.top / n)) * 1000; } }; addEventListener("scroll", () => { v ||= requestAnimationFrame(regler); }, { passive: true }); addEventListener("resize", regler); regler(); }
}
// le nom sur la têtière : la taille suit la longueur, 78 % de la largeur au plus
const champ = $("#votre-nom"), noms = $$(".nom-c"), regle = document.createElement("canvas").getContext("2d");
const ecrire = () => { const t = champ.value.trim() || "Votre nom"; regle.font = "700 100px Familjen, Arial"; const l = regle.measureText(t).width / 100 * .97; noms.forEach((n) => { n.textContent = t; n.style.setProperty("--taille", Math.min(.15, .74 / l).toFixed(4)); }); };
champ.addEventListener("input", ecrire); document.fonts.ready.then(ecrire);

$("#poussiere .deux").addEventListener("focusin", (ev) => { if (getComputedStyle(ev.currentTarget).opacity < .9) { const c = $("#poussiere-c"); scrollTo({ top: c.offsetTop + c.offsetHeight - innerHeight, behavior: "instant" }); } });
