const form = document.querySelector("#assessment-form");

for (const side of ["front", "back"]) {
  const input = document.querySelector(`#${side}-file`);
  const preview = document.querySelector(`#${side}-preview`);
  if (!input || !preview) continue;

  input.addEventListener("change", () => {
    const file = input.files[0];
    if (!file) return;
    const existing = preview.querySelector("img");
    if (existing) URL.revokeObjectURL(existing.src);
    preview.classList.add("has-image");
    preview.replaceChildren();
    const image = document.createElement("img");
    image.alt = `${side} photo preview`;
    image.src = URL.createObjectURL(file);
    preview.append(image);
  });
}

form?.addEventListener("submit", () => {
  const button = document.querySelector("#submit-button");
  button.disabled = true;
  button.querySelector("span:first-child").textContent = "Assessing photos…";
});
