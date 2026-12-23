#[cfg(desktop)]
mod lipread;

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let builder = tauri::Builder::default();

    #[cfg(desktop)]
    let builder = builder
        .plugin(tauri_plugin_dialog::init())
        .invoke_handler(tauri::generate_handler![
            lipread::lip_status,
            lipread::lip_install,
            lipread::lip_read
        ]);

    builder
        .run(tauri::generate_context!())
        .expect("error while running the app");
}
