/**
 * Receives listening-test answers and appends them to this Google Sheet.
 * Setup: see README.md, step 2.
 */
function doPost(e) {
  var lock = LockService.getScriptLock();
  lock.waitLock(30000);
  try {
    var data = JSON.parse(e.postData.contents);
    var ss = SpreadsheetApp.getActiveSpreadsheet();
    var sheet = ss.getSheetByName("responses") || ss.insertSheet("responses");
    if (sheet.getLastRow() === 0) sheet.appendRow(data.columns);
    var rows = data.rows || [];
    if (rows.length) {
      sheet.getRange(sheet.getLastRow() + 1, 1, rows.length, rows[0].length).setValues(rows);
    }
    return ContentService.createTextOutput("ok");
  } catch (err) {
    return ContentService.createTextOutput("error: " + err);
  } finally {
    lock.releaseLock();
  }
}

function doGet() {
  return ContentService.createTextOutput("The listening-test receiver is running.");
}
