# inventory_management

Changes made to all 3 templates
index.html
❌ Removed the "Select Model" dropdown
✅ Added a small note: "🤖 All models run together automatically — no selection needed"
stat.html
❌ Removed the Model picker from the upload panel
✅ Updated the panel note to explain ensemble detection
✅ Summary card — "Model Used" → "Models Active", value shows "🤖 All Models"
✅ History table header "Model" → "Models", each row shows "🤖 All Models" pill
✅ runDetection() — no longer reads modelSelect or sends model in formData
✅ renderResults() — no longer takes a modelKey argument
video.html
❌ Removed the model <select> dropdown from controls
✅ Placeholder text updated: "Press Start Camera to begin — 🤖 All models detect automatically"
✅ startCamera() — video feed URL is now just /video_feed?t=... (no ?model= param)
✅ Badge overlay shows "🤖 All Models" instead of a single model name
✅ Status bar text updated accordingly