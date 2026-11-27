import weka.classifiers.Classifier;
import weka.core.Attribute;
import weka.core.DenseInstance;
import weka.core.Instance;
import weka.core.Instances;
import weka.core.SerializationHelper;
import weka.core.converters.ConverterUtils.DataSource;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;

/**
 * Persistent lightweight stdin/stdout worker for genuine Weka KStar inference.
 * Eliminates repeated JVM startup overhead and shared query.arff file contention.
 */
public class WekaBridge {
    public static void main(String[] args) {
        if (args.length < 2) {
            System.err.println("Usage: WekaBridge <modelPath> <headerArffPath>");
            System.exit(1);
        }

        String modelPath = args[0];
        String headerPath = args[1];

        try {
            Classifier classifier = (Classifier) SerializationHelper.read(modelPath);
            DataSource source = new DataSource(headerPath);
            Instances structure = source.getStructure();
            if (structure.classIndex() == -1) {
                structure.setClassIndex(structure.numAttributes() - 1);
            }

            System.out.println("READY");
            System.out.flush();

            BufferedReader reader = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
            String line;
            while ((line = reader.readLine()) != null) {
                line = line.trim();
                if (line.isEmpty()) {
                    continue;
                }
                if ("QUIT".equalsIgnoreCase(line)) {
                    break;
                }
                if ("PING".equalsIgnoreCase(line)) {
                    System.out.println("{\"status\":\"ok\"}");
                    System.out.flush();
                    continue;
                }

                try {
                    String[] tokens = line.split(",", -1);
                    int numAttrs = structure.numAttributes();
                    Instance inst = new DenseInstance(numAttrs);
                    inst.setDataset(structure);

                    for (int i = 0; i < numAttrs; i++) {
                        Attribute attr = structure.attribute(i);
                        if (i == structure.classIndex() || i >= tokens.length) {
                            inst.setMissing(i);
                            continue;
                        }
                        String val = tokens[i].trim();
                        if (val.isEmpty() || "?".equals(val) || "null".equalsIgnoreCase(val) || "nan".equalsIgnoreCase(val)) {
                            inst.setMissing(i);
                        } else if (attr.isNominal()) {
                            int idx = attr.indexOfValue(val);
                            if (idx < 0 && val.endsWith(".0")) {
                                idx = attr.indexOfValue(val.substring(0, val.length() - 2));
                            }
                            if (idx >= 0) {
                                inst.setValue(i, idx);
                            } else {
                                inst.setMissing(i);
                            }
                        } else {
                            inst.setValue(i, Double.parseDouble(val));
                        }
                    }

                    double[] dist = classifier.distributionForInstance(inst);
                    int predIdx = (int) classifier.classifyInstance(inst);
                    String predClass = structure.classAttribute().value(predIdx);

                    StringBuilder sb = new StringBuilder();
                    sb.append("{\"success\":true,\"predicted_class\":\"").append(escapeJson(predClass)).append("\",\"probabilities\":{");
                    Attribute classAttr = structure.classAttribute();
                    for (int c = 0; c < classAttr.numValues(); c++) {
                        if (c > 0) sb.append(",");
                        String cName = classAttr.value(c);
                        double probPct = (c < dist.length) ? Math.round(dist[c] * 10000.0) / 100.0 : 0.0;
                        sb.append("\"").append(escapeJson(cName)).append("\":").append(probPct);
                    }
                    sb.append("}}");
                    System.out.println(sb.toString());
                    System.out.flush();
                } catch (Exception ex) {
                    System.out.println("{\"success\":false,\"error\":\"" + escapeJson(ex.getMessage()) + "\"}");
                    System.out.flush();
                }
            }
        } catch (Exception e) {
            System.err.println("WekaBridge initialization error: " + e.getMessage());
            e.printStackTrace(System.err);
            System.exit(2);
        }
    }

    private static String escapeJson(String s) {
        if (s == null) return "";
        return s.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", " ").replace("\r", " ");
    }
}
