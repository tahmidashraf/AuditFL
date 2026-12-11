const solc = require('solc');
const fs = require('fs');
const src = fs.readFileSync(require('path').join(__dirname, '..', 'contracts', 'BRACEAudit.sol'), 'utf8');
const input = {language:'Solidity', sources:{'BRACEAudit.sol':{content:src}},
  settings:{optimizer:{enabled:true,runs:200}, outputSelection:{'*':{'*':['abi','evm.bytecode.object','evm.deployedBytecode.object']}}}};
const out = JSON.parse(solc.compile(JSON.stringify(input)));
if (out.errors) for (const e of out.errors) if (e.severity==='error') { console.error(e.formattedMessage); process.exit(1);}
const c = out.contracts['BRACEAudit.sol']['BRACEAudit'];
fs.writeFileSync('bytecode.txt', c.evm.bytecode.object);
fs.writeFileSync('abi.json', JSON.stringify(c.abi));
console.log('COMPILED OK. creation bytecode bytes:', c.evm.bytecode.object.length/2, 'runtime bytes:', c.evm.deployedBytecode.object.length/2);
