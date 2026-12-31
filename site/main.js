const status = document.getElementById("status");

for (const button of document.querySelectorAll(".copy")) {
  button.addEventListener("click", async () => {
    const code = button.parentElement.querySelector("code");
    try {
      await navigator.clipboard.writeText(code.textContent);
      button.textContent = "Copied";
      status.textContent = "Command copied";
    } catch {
      getSelection().selectAllChildren(code);
      button.textContent = "Selected";
      status.textContent = "Copy was blocked. The command is selected, so you can copy it with the keyboard.";
    }
    setTimeout(() => {
      button.textContent = "Copy";
      status.textContent = "";
    }, 2500);
  });
}

// Same rule as src/oramemvid/entity_profile.py: distinct values at 0.5 or more contradict,
// and values sort by confidence. On a tie the older card, the Runbook one, comes first.
const slider = document.getElementById("confidence");
const junction = document.getElementById("junction");
const FRANKFURT = 0.95;

function update() {
  const ashburn = Number(slider.value);
  const contradiction = ashburn >= 0.5;
  const ashburnFirst = ashburn >= FRANKFURT;
  junction.classList.toggle("clear", !contradiction);
  document.getElementById("flag").textContent = String(contradiction);
  document.querySelector("#sign-ashburn .conf b").textContent = ashburn.toFixed(2);
  document.querySelector("#sign-ashburn .rank").textContent = ashburnFirst ? "Ranked first" : "Ranked second";
  document.querySelector("#sign-frankfurt .rank").textContent = ashburnFirst ? "Ranked second" : "Ranked first";
  slider.setAttribute("aria-valuetext", ashburn.toFixed(2));
  document.getElementById("why").textContent = contradiction
    ? "Both values have a confidence of 0.50 or more, so recall flags the slot."
    : "The Runbook value is below 0.50, so recall returns both values without a flag.";
}

document.querySelector(".control").hidden = false;
slider.addEventListener("input", update);
update();
