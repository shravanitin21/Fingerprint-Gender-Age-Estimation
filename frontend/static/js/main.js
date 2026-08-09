// Wait for the DOM to load
document.addEventListener("DOMContentLoaded", function () {
  const fileInput = document.querySelector('input[name="fingerprint"]');
  const container = document.querySelector(".container");

  if (fileInput) {
    // Create an img element to preview
    const preview = document.createElement("img");
    preview.style.display = "none";
    preview.style.width = "200px";
    preview.style.marginTop = "15px";
    preview.style.border = "1px solid #ccc";
    preview.style.borderRadius = "5px";

    container.appendChild(preview);

    // Listen for file change
    fileInput.addEventListener("change", function () {
      const file = fileInput.files[0];
      if (file) {
        const reader = new FileReader();
        reader.onload = function (e) {
          preview.src = e.target.result;
          preview.style.display = "block";
        };
        reader.readAsDataURL(file);
      } else {
        preview.style.display = "none";
      }
    });
  }
});
