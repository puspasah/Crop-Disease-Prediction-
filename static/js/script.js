document.addEventListener("DOMContentLoaded", () => {
  // -------------------------------
  // 1. Leaf image selection & preview
  // -------------------------------
  const fileInput = document.getElementById("fileInput");
  const fileName = document.getElementById("fileName");
  const imagePreview = document.getElementById("imagePreview");

  const t = window.appText || {};
  const noImage = t.noImageSelected || "No image selected";

  let previewUrl = null;

  // Hide preview when the page first loads
  if (imagePreview) {
    imagePreview.hidden = true;
    imagePreview.removeAttribute("src");
  }

  if (fileName) {
    fileName.textContent = noImage;
  }

  if (fileInput) {
    fileInput.addEventListener("change", () => {
      const file = fileInput.files && fileInput.files[0];

      // No file selected
      if (!file) {
        if (fileName) fileName.textContent = noImage;

        if (imagePreview) {
          imagePreview.hidden = true;
          imagePreview.removeAttribute("src");
        }

        if (previewUrl) {
          URL.revokeObjectURL(previewUrl);
          previewUrl = null;
        }

        return;
      }

      // Only allow image files
      if (!file.type.startsWith("image/")) {
        alert("Please choose an image file.");

        fileInput.value = "";

        if (fileName) fileName.textContent = noImage;

        if (imagePreview) {
          imagePreview.hidden = true;
          imagePreview.removeAttribute("src");
        }

        return;
      }

      if (fileName) {
        fileName.textContent = file.name;
      }

      if (imagePreview) {
        if (previewUrl) {
          URL.revokeObjectURL(previewUrl);
        }

        previewUrl = URL.createObjectURL(file);
        imagePreview.src = previewUrl;
        imagePreview.alt = "Selected leaf preview";
        imagePreview.hidden = false;
      }
    });
  }

  // -------------------------------
  // 2. Nearby Agriculture Help
  // -------------------------------
  const findButton = document.getElementById("findNearbyHelp");
  const status = document.getElementById("nearbyStatus");

  const setStatus = (message) => {
    if (status) {
      status.textContent = message;
    }
  };

  const esc = (value) =>
    String(value ?? "").replace(/[&<>"']/g, (ch) => ({
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;"
    }[ch]));

  // Display fertilizer shops or agriculture offices
  function renderPlaces(targetId, places) {
    const target = document.getElementById(targetId);

    if (!target) return;

    if (places && places.length) {
      target.innerHTML = places.map((place) => `
        <div class="place">
          <strong>${esc(place.name || "Name not available")}</strong>
          <br>
          ${esc(place.address || t.addressNotListed || "Address not listed")}
          <br>
          ${esc(place.phone || t.phoneNotListed || "Phone not listed")}
          ${
            place.maps_url
              ? ` · <a target="_blank" rel="noopener" href="${esc(place.maps_url)}">${esc(t.openInMaps || "Open in Maps")}</a>`
              : ""
          }
        </div>
      `).join("");
    } else {
      target.innerHTML = `<p>${esc(t.unableNearby || "No nearby results found.")}</p>`;
    }
  }

  if (findButton) {
    findButton.addEventListener("click", () => {
      // Check browser location support
      if (!navigator.geolocation) {
        setStatus(t.locationUnsupported || "Your browser does not support location access.");
        return;
      }

      setStatus(t.requestingLocation || "Requesting location permission...");

      navigator.geolocation.getCurrentPosition(
        async (position) => {
          setStatus(t.searchingNearby || "Searching nearby agriculture help...");

          try {
            const response = await fetch("/nearby-help", {
              method: "POST",
              headers: {
                "Content-Type": "application/json"
              },
              body: JSON.stringify({
                latitude: position.coords.latitude,
                longitude: position.coords.longitude,
                language: window.selectedLanguage || "en"
              })
            });

            const data = await response.json();

            if (!response.ok) {
              throw new Error(
                data.error || t.unableNearby || "Unable to load nearby help."
              );
            }

            // Fertilizer shops
            renderPlaces("fertilizerShops", data.fertilizer_shops);

            // Government agriculture offices
            renderPlaces("agricultureOffices", data.agriculture_offices);

            // Helpline numbers
            const helplineTarget = document.getElementById("helplineNumbers");

            if (helplineTarget) {
              const helplines = data.helplines || [];

              helplineTarget.innerHTML = helplines.length
                ? helplines.map((helpline) => `
                    <div class="place">
                      <strong>${esc(helpline.name || "Agriculture helpline")}</strong>
                      <br>
                      ${esc(helpline.phone || "Phone not listed")}
                      <br>
                      ${esc(helpline.description || "")}
                    </div>
                  `).join("")
                : `<p>${esc(t.unableNearby || "No helpline details available.")}</p>`;
            }

            // Map search links
            const fallbackTarget = document.getElementById("fallbackLinks");

            if (fallbackTarget) {
              const names = {
                fertilizer_shops: t.searchFertilizerShops || "Find fertilizer shops on Maps",
                agriculture_offices: t.searchAgricultureOffices || "Find agriculture offices on Maps",
                kvk: t.searchKvk || "Find Krishi Vigyan Kendra on Maps"
              };

              const links = data.fallback_links || {};

              fallbackTarget.innerHTML = Object.entries(links).map(([key, url]) => `
                <p>
                  <a target="_blank" rel="noopener" href="${esc(url)}">
                    ${esc(names[key] || t.openMapSearch || "Open map search")}
                  </a>
                </p>
              `).join("");
            }

            setStatus(
              data.error ||
              t.nearbyLoaded ||
              "Nearby agriculture help loaded."
            );
          } catch (error) {
            setStatus(
              error.message ||
              t.unableNearby ||
              "Unable to load nearby agriculture help."
            );
          }
        },
        () => {
          setStatus(
            t.locationDenied ||
            "Location permission was denied. Please allow location access and try again."
          );
        }
      );
    });
  }
});